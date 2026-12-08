#pragma once

#include <cstddef>
#include <vector>

namespace omni {

struct Shape {
    std::size_t batch{};
    std::size_t outputs{};
    std::size_t features{};
};

// Computes Y[b, i] = max_j(W[i, j] + X[b, j]).
// W is row-major [outputs, features], X is row-major [batch, features].
// All inputs must be finite. Empty dimensions are rejected.
std::vector<float> maxplus_linear(
    const std::vector<float>& weights,
    const std::vector<float>& input,
    Shape shape);

} // namespace omni
