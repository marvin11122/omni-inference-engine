#include "omni/maxplus.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void expect_close(const std::vector<float>& actual, const std::vector<float>& expected,
                  float atol = 1.0e-6F) {
    expect(actual.size() == expected.size(), "output size mismatch");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (std::fabs(actual[i] - expected[i]) > atol) {
            throw std::runtime_error("numeric mismatch at index " + std::to_string(i));
        }
    }
}
void test_hand_computed() {
    // W = [[1,2,3],[-1,4,0]], X = [[10,20,30],[2,1,-1]]
    // Y = [[33,30],[3,5]]
    const auto y = omni::maxplus_linear(
        {1,2,3,-1,4,0}, {10,20,30,2,1,-1}, {2,2,3});
    expect_close(y, {33,30,3,5});
}
void test_deterministic_random() {
    constexpr std::size_t B = 7, O = 5, K = 11;
    std::mt19937 rng(0x0BADC0DEU);
    std::uniform_real_distribution<float> dist(-5.0F, 5.0F);
    std::vector<float> w(O*K), x(B*K);
    for (auto& v : w) v = dist(rng);
    for (auto& v : x) v = dist(rng);
    const auto y1 = omni::maxplus_linear(w, x, {B,O,K});
    const auto y2 = omni::maxplus_linear(w, x, {B,O,K});
    expect_close(y1, y2, 0.0F);
}
void test_invalid_shapes_and_values() {
    bool threw = false;
    try { (void)omni::maxplus_linear({1.0F}, {1.0F}, {0,1,1}); }
    catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "zero batch must throw");

    threw = false;
    try { (void)omni::maxplus_linear({1.0F}, {1.0F,2.0F}, {1,1,1}); }
    catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "wrong input length must throw");

    threw = false;
    try { (void)omni::maxplus_linear({std::numeric_limits<float>::infinity()}, {1.0F}, {1,1,1}); }
    catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "infinite weights must throw");

    threw = false;
    try { (void)omni::maxplus_linear({1.0F}, {std::numeric_limits<float>::quiet_NaN()}, {1,1,1}); }
    catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "NaN input must throw");

    threw = false;
    try {
        (void)omni::maxplus_linear({}, {}, {1, std::numeric_limits<std::size_t>::max(), 2});
    } catch (const std::overflow_error&) { threw = true; }
    expect(threw, "overflowing shape product must throw");
}
} // namespace

int main() {
    try {
        test_hand_computed();
        test_deterministic_random();
        test_invalid_shapes_and_values();
        std::cout << "PASS: 3 test groups\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
