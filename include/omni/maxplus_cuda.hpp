#pragma once
#include <cstddef>

namespace omni {
// Host-pointer CUDA entry point. Allocates device buffers for this call.
// Throws std::invalid_argument/std::overflow_error/std::runtime_error on failure.
void maxplus_linear_cuda(const float* weights, const float* input, float* output,
                         std::size_t batch, std::size_t outputs, std::size_t features);
}
