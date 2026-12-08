#include "omni/maxplus_cuda.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace omni {
namespace {
std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::overflow_error(label);
    return a * b;
}
void validate_finite(const float* values, std::size_t count, const char* label) {
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(values[i])) throw std::invalid_argument(label);
}
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
class DeviceBuffers {
public:
    float *w{nullptr}, *x{nullptr}, *y{nullptr};
    ~DeviceBuffers() { if (y) cudaFree(y); if (x) cudaFree(x); if (w) cudaFree(w); }
};
__global__ void maxplus_kernel(const float* weights, const float* input, float* output,
                               std::size_t batch, std::size_t outputs, std::size_t features) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = batch * outputs;
    if (index >= total) return;
    const std::size_t b = index / outputs;
    const std::size_t i = index % outputs;
    float best = -CUDART_INF_F;
    for (std::size_t j = 0; j < features; ++j) {
        const float candidate = weights[i * features + j] + input[b * features + j];
        best = candidate > best ? candidate : best;
    }
    output[index] = best;
}
} // namespace

void maxplus_linear_cuda(const float* weights, const float* input, float* output,
                         std::size_t batch, std::size_t outputs, std::size_t features) {
    if (!weights || !input || !output || !batch || !outputs || !features)
        throw std::invalid_argument("null pointer or zero dimension");
    const auto wc = checked_mul(outputs, features, "weight element count overflow");
    const auto xc = checked_mul(batch, features, "input element count overflow");
    const auto yc = checked_mul(batch, outputs, "output element count overflow");
    const auto wb = checked_mul(wc, sizeof(float), "weight byte count overflow");
    const auto xb = checked_mul(xc, sizeof(float), "input byte count overflow");
    const auto yb = checked_mul(yc, sizeof(float), "output byte count overflow");
    validate_finite(weights, wc, "weights must be finite");
    validate_finite(input, xc, "input must be finite");

    DeviceBuffers d;
    check(cudaMalloc(reinterpret_cast<void**>(&d.w), wb), "cudaMalloc(weights)");
    check(cudaMalloc(reinterpret_cast<void**>(&d.x), xb), "cudaMalloc(input)");
    check(cudaMalloc(reinterpret_cast<void**>(&d.y), yb), "cudaMalloc(output)");
    check(cudaMemcpy(d.w, weights, wb, cudaMemcpyHostToDevice), "copy weights");
    check(cudaMemcpy(d.x, input, xb, cudaMemcpyHostToDevice), "copy input");
    constexpr unsigned threads = 256;
    const std::size_t block_count = (yc + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned>::max())
        throw std::overflow_error("CUDA grid dimension overflow");
    maxplus_kernel<<<static_cast<unsigned>(block_count), threads>>>(d.w, d.x, d.y, batch, outputs, features);
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "kernel execution");
    check(cudaMemcpy(output, d.y, yb, cudaMemcpyDeviceToHost), "copy output");
}
} // namespace omni
