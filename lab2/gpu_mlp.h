#pragma once
#include <memory>
#include <opencv2/core.hpp>

/** Однослойный MLP: вычисления и обновление весов выполняются на CUDA GPU. */
class GpuMlp {
public:
    GpuMlp(int width, bool tanhActivation, int seed);
    ~GpuMlp();
    GpuMlp(const GpuMlp&) = delete;
    GpuMlp& operator=(const GpuMlp&) = delete;
    /** Одна эпоха Adam по перемешанным мини-пакетам. */
    void trainEpoch(const cv::Mat& images, const cv::Mat& targets);
    /** Вероятности классов для всех строк входной матрицы. */
    cv::Mat predict(const cv::Mat& images);
    /** Снимок и восстановление весов для ранней остановки. */
    void saveBest();
    void restoreBest();
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
