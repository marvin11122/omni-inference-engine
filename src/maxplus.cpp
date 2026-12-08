#include "omni/maxplus.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni {
namespace {
std::size_t checked_product(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(what);
    }
    return a * b;
}
void require_finite(const std::vector<float>& values, const char* what) {
    for (float value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(what);
        }
    }
}
} // namespace

std::vector<float> maxplus_linear(
    const std::vector<float>& weights,
    const std::vector<float>& input,
    Shape shape) {
    if (shape.batch == 0 || shape.outputs == 0 || shape.features == 0) {
        throw std::invalid_argument("all dimensions must be greater than zero");
    }
    const auto weight_count = checked_product(shape.outputs, shape.features, "weight size overflow");
    const auto input_count = checked_product(shape.batch, shape.features, "input size overflow");
    const auto output_count = checked_product(shape.batch, shape.outputs, "output size overflow");
    if (weights.size() != weight_count || input.size() != input_count) {
        throw std::invalid_argument("input buffer size does not match shape");
    }
    require_finite(weights, "weights must contain only finite values");
    require_finite(input, "input must contain only finite values");

    std::vector<float> output(output_count, -std::numeric_limits<float>::infinity());
    for (std::size_t b = 0; b < shape.batch; ++b) {
        for (std::size_t i = 0; i < shape.outputs; ++i) {
            float best = -std::numeric_limits<float>::infinity();
            for (std::size_t j = 0; j < shape.features; ++j) {
                const float candidate = weights[i * shape.features + j]
                                      + input[b * shape.features + j];
                if (candidate > best) best = candidate;
            }
            output[b * shape.outputs + i] = best;
        }
    }
    return output;
}
} // namespace omni
