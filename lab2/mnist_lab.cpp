/** @file
 * Распознавание цифр MNIST: обучение MLP, выбор ширины и оценка на тесте.
 */
#include <opencv2/core.hpp>
#include "gpu_mlp.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
const int pixels = 784;
const int classes = 10;

/** Выборка: строки матриц и метки соответствуют одним и тем же изображениям. */
struct Data {
    cv::Mat images;          ///< Пиксели 28×28, нормированные в диапазон [0, 1].
    cv::Mat targets;         ///< Целевые векторы one-hot из 10 элементов.
    std::vector<int> labels; ///< Метки цифр от 0 до 9.
};

/** Читает четырёхбайтовое целое в порядке байтов формата IDX. */
uint32_t readInt(std::istream& file) {
    unsigned char bytes[4];
    if (!file.read(reinterpret_cast<char*>(bytes), 4))
        throw std::runtime_error("Incomplete IDX header");
    return (uint32_t(bytes[0]) << 24) | (uint32_t(bytes[1]) << 16) |
           (uint32_t(bytes[2]) << 8) | bytes[3];
}

/** Загружает изображения и метки MNIST из пары IDX-файлов.
 * @param directory Каталог распакованных файлов.
 * @param name Префикс пары: `train` или `t10k`.
 * @return Нормированные изображения и соответствующие целевые значения.
 * @throws std::runtime_error Если файлы отсутствуют или содержат некорректные данные.
 */
Data loadData(const fs::path& directory, const std::string& name) {
    std::ifstream images(directory / (name + "-images-idx3-ubyte"), std::ios::binary);
    std::ifstream labels(directory / (name + "-labels-idx1-ubyte"), std::ios::binary);
    if (!images || !labels) throw std::runtime_error("Cannot open MNIST files in " + directory.string());
    if (readInt(images) != 2051) throw std::runtime_error("Invalid image file");
    unsigned count = readInt(images), rows = readInt(images), cols = readInt(images);
    if (readInt(labels) != 2049 || readInt(labels) != count || rows != 28 || cols != 28 || count == 0 || count > 100000)
        throw std::runtime_error("Invalid MNIST dimensions");
    std::vector<unsigned char> imageBytes(size_t(count) * pixels), labelBytes(count);
    if (!images.read(reinterpret_cast<char*>(imageBytes.data()), imageBytes.size()) ||
        !labels.read(reinterpret_cast<char*>(labelBytes.data()), count))
        throw std::runtime_error("Incomplete MNIST data");
    Data data;
    data.images = cv::Mat(count, pixels, CV_32F);
    data.targets = cv::Mat::zeros(count, classes, CV_32F);
    data.labels.resize(count);
    for (unsigned i = 0; i < count; ++i) {
        if (labelBytes[i] >= classes) throw std::runtime_error("Invalid MNIST label");
        data.labels[i] = labelBytes[i];
        data.targets.at<float>(i, labelBytes[i]) = 1.0f;
        for (int j = 0; j < pixels; ++j)
            data.images.at<float>(i, j) = imageBytes[size_t(i) * pixels + j] / 255.0f;
    }
    return data;
}

/** Копирует изображения с указанными индексами и соответствующие им метки. */
Data selectRows(const Data& source, const std::vector<int>& indices) {
    Data result;
    result.images.create(indices.size(), pixels, CV_32F);
    result.targets.create(indices.size(), classes, CV_32F);
    for (size_t i = 0; i < indices.size(); ++i) {
        source.images.row(indices[i]).copyTo(result.images.row(i));
        source.targets.row(indices[i]).copyTo(result.targets.row(i));
        result.labels.push_back(source.labels[indices[i]]);
    }
    return result;
}

/** Средний квадрат ошибки по выходам сети и доля правильных ответов. */
struct Metrics { double loss, accuracy; };

/** Оценивает сеть на непустой выборке; класс определяется максимумом выхода. */
Metrics evaluate(GpuMlp& model, const Data& data) {
    cv::Mat output = model.predict(data.images);
    double loss = 0;
    int correct = 0;
    for (int i = 0; i < output.rows; ++i) {
        int prediction = 0;
        for (int j = 0; j < classes; ++j) {
            float value = output.at<float>(i, j);
            double error = value - data.targets.at<float>(i, j);
            loss += error * error;
            if (value > output.at<float>(i, prediction)) prediction = j;
        }
        correct += prediction == data.labels[i];
    }
    return {loss / (output.rows * classes), double(correct) / output.rows};
}

/** Метрики лучших по validation loss весов и число выполненных итераций.
 * test остаётся нулевым, если тестовая оценка не запрашивалась.
 */
struct Outcome { Metrics train, val, test; int epochs; };

/** Обучает MLP, записывает историю и восстанавливает лучшие по validation loss веса.
 * Обучение останавливается после четырёх итераций без улучшения.
 * @param name Имя эксперимента и префикс файла истории.
 * @param width Число нейронов скрытого слоя.
 * @param tanh Выбрать tanh вместо leaky ReLU для активации сети.
 * @param seed Начальное состояние генератора весов и перемешивания.
 * @param epochs Максимальное число эпох обучения.
 * @param training Обучающая выборка.
 * @param validation Выборка для контроля и выбора весов.
 * @param test Отдельная тестовая выборка.
 * @param output Каталог для CSV с историей.
 * @param evaluateTest Вычислять ли метрики на тестовой выборке.
 * @return Метрики восстановленной модели и число выполненных итераций.
 */
Outcome train(const std::string& name, int width, bool tanh, int seed, int epochs,
              const Data& training, const Data& validation, const Data& test,
              const fs::path& output, bool evaluateTest) {
    GpuMlp model(width, tanh, seed);
    std::ofstream history(output / (name + "_history.csv"));
    if (!history) throw std::runtime_error("Cannot write history");
    history << "epoch,train_loss,train_accuracy,val_loss,val_accuracy\n";
    double bestLoss = 1e30;
    int stale = 0, completed = 0;
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        model.trainEpoch(training.images, training.targets);
        Metrics tr = evaluate(model, training), val = evaluate(model, validation);
        history << epoch << ',' << tr.loss << ',' << tr.accuracy << ',' << val.loss << ',' << val.accuracy << '\n';
        std::cout << name << " iteration " << epoch << " val_loss=" << val.loss << " val_accuracy=" << val.accuracy << std::endl;
        completed = epoch;
        if (val.loss < bestLoss) {
            bestLoss = val.loss;
            model.saveBest();
            stale = 0;
        } else if (++stale >= 4) {
            std::cout << name << " early stopping after " << epoch << " iterations" << std::endl;
            break;
        }
    }
    model.restoreBest();
    Outcome result{evaluate(model, training), evaluate(model, validation), {}, completed};
    if (evaluateTest) result.test = evaluate(model, test);
    return result;
}

/** Загружает MNIST, ищет ширину и сравнивает две сети; параметры описаны в README. */
int main(int argc, char** argv) {
    try {
        if (argc != 1) throw std::runtime_error(std::string("Usage: ") + argv[0]);
        const fs::path dataDir = "data/MNIST/raw", output = "results";
        constexpr int epochs = 30, minWidth = 40, maxWidth = 50, seeds = 5;
        int deviceCount = 0;
        cudaError_t deviceStatus = cudaGetDeviceCount(&deviceCount);
        if (deviceStatus != cudaSuccess || deviceCount == 0)
            throw std::runtime_error(std::string("CUDA GPU unavailable: ") + cudaGetErrorString(deviceStatus));
        cudaDeviceProp device{};
        if (cudaGetDeviceProperties(&device, 0) != cudaSuccess || cudaSetDevice(0) != cudaSuccess)
            throw std::runtime_error("Cannot initialize CUDA device 0");
        std::cout << "CUDA device: " << device.name << std::endl;
        Data all = loadData(dataDir, "train"), test = loadData(dataDir, "t10k");
        if (all.labels.size() != 60000 || test.labels.size() != 10000)
            throw std::runtime_error("Expected MNIST 60000/10000 examples");
        std::vector<int> ids(all.labels.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::mt19937 rng(42);
        std::shuffle(ids.begin(), ids.end(), rng);
        std::vector<int> trainIds(ids.begin(), ids.begin() + 54000);
        Data training = selectRows(all, trainIds);
        Data validation = selectRows(all, std::vector<int>(ids.begin() + 54000, ids.end()));
        fs::create_directories(output);
        std::ofstream summary(output / "summary.csv");
        if (!summary) throw std::runtime_error("Cannot write summary");
        summary << "name,width,activation,seed,train_size,epochs,train_loss,train_accuracy,val_loss,val_accuracy,test_loss,test_accuracy,overfitting_gap,parameters\n";
        auto record = [&](const std::string& name, int width, bool tanh, int seed, int size, const Outcome& result, bool hasTest) {
            summary << name << ',' << width << ',' << (tanh ? "tanh" : "leaky_relu") << ',' << seed << ',' << size << ',' << result.epochs << ','
                    << result.train.loss << ',' << result.train.accuracy << ',' << result.val.loss << ',' << result.val.accuracy << ',';
            if (hasTest) summary << result.test.loss << ',' << result.test.accuracy;
            else summary << ',';
            summary << ',' << result.train.accuracy - result.val.accuracy << ',' << (pixels + 1) * width + (width + 1) * classes << '\n';
            summary.flush();
        };
        int selected = 0;
        for (int width = minWidth; width <= maxWidth; ++width) {
            bool pass = true;
            for (int seed = 42; seed < 42 + seeds; ++seed) {
                std::string name = "search_" + std::to_string(width) + "_seed_" + std::to_string(seed);
                Outcome result = train(name, width, false, seed, epochs, training, validation, test, output, false);
                record(name, width, false, seed, training.images.rows, result, false);
                if (result.val.accuracy < 0.97) pass = false;
            }
            if (pass) { selected = width; break; }
        }
        if (!selected) {
            selected = maxWidth;
            std::cout << "No width passed validation; using " << selected << " for comparison only.\n";
        } else std::cout << "Selected width: " << selected << '\n';
        Outcome full = train("full_relu", selected, false, 42, epochs, training, validation, test, output, true);
        record("full_relu", selected, false, 42, training.images.rows, full, true);
        std::shuffle(trainIds.begin(), trainIds.end(), rng);
        trainIds.resize(20000);
        Data subset = selectRows(all, trainIds);
        Outcome small = train("subset_20k_tanh", selected, true, 42, epochs, subset, validation, test, output, true);
        record("subset_20k_tanh", selected, true, 42, subset.images.rows, small, true);
        std::cout << "Test accuracy: full=" << full.test.accuracy << " subset=" << small.test.accuracy << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
