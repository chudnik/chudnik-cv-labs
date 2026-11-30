/** @file CUDA/cuBLAS реализация MLP с мини-пакетным Adam. */
#include "gpu_mlp.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int input = 784, output = 10, batch = 256;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error " + std::to_string(int(status)));
}
/** Буфер на устройстве с автоматическим освобождением. */
struct Buffer {
    float* ptr = nullptr;
    explicit Buffer(size_t size) { check(cudaMalloc(&ptr, size * sizeof(float))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
__global__ void activate(float* h, int width, int n, bool useTanh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width * n) {
        float x = h[i];
        h[i] = useTanh ? tanhf(x) : (x > 0 ? x : 0.01f * x);
    }
}
__global__ void softmax(float* y, int n) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    float maxValue = y[s * output];
    for (int j = 1; j < output; ++j) maxValue = fmaxf(maxValue, y[s * output + j]);
    float sum = 0;
    for (int j = 0; j < output; ++j) { float v = expf(y[s * output + j] - maxValue); y[s * output + j] = v; sum += v; }
    for (int j = 0; j < output; ++j) y[s * output + j] /= sum;
}
__global__ void outputGradient(float* y, const float* target, int count, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = (y[i] - target[i]) / n;
}
__global__ void hiddenGradient(float* gradient, const float* h, int count, bool useTanh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) gradient[i] *= useTanh ? (1 - h[i] * h[i]) : (h[i] > 0 ? 1.0f : 0.01f);
}
__global__ void addBias(float* values, const float* bias, int rows, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * n) values[i] += bias[i % rows];
}
__global__ void biasGradient(const float* grad, float* result, int rows, int n) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) { float sum = 0; for (int i = 0; i < n; ++i) sum += grad[i * rows + r]; result[r] = sum; }
}
__global__ void adam(float* weights, const float* gradient, float* m, float* v, int count, float c1, float c2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float g = gradient[i];
        m[i] = 0.9f * m[i] + 0.1f * g;
        v[i] = 0.999f * v[i] + 0.001f * g * g;
        weights[i] -= 0.001f * (m[i] / c1) / (sqrtf(v[i] / c2) + 1e-8f);
    }
}
int blocks(int n) { return (n + 255) / 256; }
}

struct GpuMlp::Impl {
    int width, step = 0;
    bool useTanh;
    std::mt19937 rng;
    cublasHandle_t handle = nullptr;
    // Весовые матрицы хранятся в column-major, примеры — столбцами.
    Buffer w1, w2, b1, b2, m1, m2, mb1, mb2, v1, v2, vb1, vb2;
    Buffer gw1, gw2, gb1, gb2, x, target, h, y, dh;
    std::vector<float> best1, best2, bestb1, bestb2;
    Impl(int width, bool useTanh, int seed)
        : width(width), useTanh(useTanh), rng(seed),
          w1(width*input), w2(output*width), b1(width), b2(output),
          m1(width*input), m2(output*width), mb1(width), mb2(output),
          v1(width*input), v2(output*width), vb1(width), vb2(output),
          gw1(width*input), gw2(output*width), gb1(width), gb2(output),
          x(input*batch), target(output*batch), h(width*batch), y(output*batch), dh(width*batch),
          best1(width*input), best2(output*width), bestb1(width), bestb2(output) {
        check(cublasCreate(&handle));
        std::normal_distribution<float> normal(0, 1);
        std::vector<float> initial(width*input);
        for (float& value : initial) value = normal(rng) * std::sqrt(2.0f / input);
        check(cudaMemcpy(w1.ptr, initial.data(), initial.size()*sizeof(float), cudaMemcpyHostToDevice));
        initial.resize(output*width);
        for (float& value : initial) value = normal(rng) * std::sqrt(2.0f / width);
        check(cudaMemcpy(w2.ptr, initial.data(), initial.size()*sizeof(float), cudaMemcpyHostToDevice));
        for (auto item : {std::pair<float*, int>{b1.ptr,width}, {b2.ptr,output}, {m1.ptr,width*input}, {m2.ptr,output*width}, {mb1.ptr,width}, {mb2.ptr,output}, {v1.ptr,width*input}, {v2.ptr,output*width}, {vb1.ptr,width}, {vb2.ptr,output}})
            check(cudaMemset(item.first, 0, item.second*sizeof(float)));
    }
    ~Impl() { if (handle) cublasDestroy(handle); }
    void gemm(cublasOperation_t a, cublasOperation_t b, int m, int n, int k, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
        const float one = 1, zero = 0;
        check(cublasSgemm(handle, a, b, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc));
    }
    void forward(int n) {
        gemm(CUBLAS_OP_N,CUBLAS_OP_N,width,n,input,w1.ptr,width,x.ptr,input,h.ptr,width);
        addBias<<<blocks(width*n),256>>>(h.ptr,b1.ptr,width,n);
        activate<<<blocks(width*n),256>>>(h.ptr,width,n,useTanh);
        gemm(CUBLAS_OP_N,CUBLAS_OP_N,output,n,width,w2.ptr,output,h.ptr,width,y.ptr,output);
        addBias<<<blocks(output*n),256>>>(y.ptr,b2.ptr,output,n);
        softmax<<<blocks(n),256>>>(y.ptr,n);
        check(cudaGetLastError());
    }
    void update(float* w, float* g, float* m, float* v, int count) {
        adam<<<blocks(count),256>>>(w,g,m,v,count,1-std::pow(0.9f,step),1-std::pow(0.999f,step));
    }
    void backward(int n) {
        outputGradient<<<blocks(output*n),256>>>(y.ptr,target.ptr,output*n,n);
        gemm(CUBLAS_OP_T,CUBLAS_OP_N,width,n,output,w2.ptr,output,y.ptr,output,dh.ptr,width);
        hiddenGradient<<<blocks(width*n),256>>>(dh.ptr,h.ptr,width*n,useTanh);
        gemm(CUBLAS_OP_N,CUBLAS_OP_T,output,width,n,y.ptr,output,h.ptr,width,gw2.ptr,output);
        gemm(CUBLAS_OP_N,CUBLAS_OP_T,width,input,n,dh.ptr,width,x.ptr,input,gw1.ptr,width);
        biasGradient<<<blocks(output),256>>>(y.ptr,gb2.ptr,output,n);
        biasGradient<<<blocks(width),256>>>(dh.ptr,gb1.ptr,width,n);
        ++step;
        update(w1.ptr,gw1.ptr,m1.ptr,v1.ptr,width*input);
        update(w2.ptr,gw2.ptr,m2.ptr,v2.ptr,output*width);
        update(b1.ptr,gb1.ptr,mb1.ptr,vb1.ptr,width);
        update(b2.ptr,gb2.ptr,mb2.ptr,vb2.ptr,output);
        check(cudaGetLastError());
    }
};
GpuMlp::GpuMlp(int width, bool activation, int seed) : impl(std::make_unique<Impl>(width, activation, seed)) {}
GpuMlp::~GpuMlp() = default;
void GpuMlp::trainEpoch(const cv::Mat& images, const cv::Mat& targets) {
    std::vector<int> indices(images.rows);
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), impl->rng);
    std::vector<float> x(input*batch), t(output*batch);
    for (int start = 0; start < images.rows; start += batch) {
        int n = std::min(batch, images.rows-start);
        for (int i = 0; i < n; ++i) {
            std::copy_n(images.ptr<float>(indices[start+i]), input, x.data()+i*input);
            std::copy_n(targets.ptr<float>(indices[start+i]), output, t.data()+i*output);
        }
        check(cudaMemcpy(impl->x.ptr,x.data(),n*input*sizeof(float),cudaMemcpyHostToDevice));
        check(cudaMemcpy(impl->target.ptr,t.data(),n*output*sizeof(float),cudaMemcpyHostToDevice));
        impl->forward(n);
        impl->backward(n);
    }
    check(cudaDeviceSynchronize());
}
cv::Mat GpuMlp::predict(const cv::Mat& images) {
    cv::Mat result(images.rows, output, CV_32F);
    for (int start = 0; start < images.rows; start += batch) {
        int n = std::min(batch, images.rows-start);
        check(cudaMemcpy(impl->x.ptr,images.ptr<float>(start),n*input*sizeof(float),cudaMemcpyHostToDevice));
        impl->forward(n);
        check(cudaMemcpy(result.ptr<float>(start),impl->y.ptr,n*output*sizeof(float),cudaMemcpyDeviceToHost));
    }
    return result;
}
void GpuMlp::saveBest() {
    for (auto pair : {std::pair<std::vector<float>*,float*>{&impl->best1,impl->w1.ptr}, {&impl->best2,impl->w2.ptr}, {&impl->bestb1,impl->b1.ptr}, {&impl->bestb2,impl->b2.ptr}})
        check(cudaMemcpy(pair.first->data(),pair.second,pair.first->size()*sizeof(float),cudaMemcpyDeviceToHost));
}
void GpuMlp::restoreBest() {
    for (auto pair : {std::pair<std::vector<float>*,float*>{&impl->best1,impl->w1.ptr}, {&impl->best2,impl->w2.ptr}, {&impl->bestb1,impl->b1.ptr}, {&impl->bestb2,impl->b2.ptr}})
        check(cudaMemcpy(pair.second,pair.first->data(),pair.first->size()*sizeof(float),cudaMemcpyHostToDevice));
}
