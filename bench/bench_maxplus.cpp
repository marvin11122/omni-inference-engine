#include "omni/maxplus.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::size_t batch = argc > 1 ? static_cast<std::size_t>(std::stoull(argv[1])) : 64;
    const std::size_t outputs = argc > 2 ? static_cast<std::size_t>(std::stoull(argv[2])) : 256;
    const std::size_t features = argc > 3 ? static_cast<std::size_t>(std::stoull(argv[3])) : 256;
    const std::size_t repeats = argc > 4 ? static_cast<std::size_t>(std::stoull(argv[4])) : 20;
    if (!batch || !outputs || !features || !repeats) {
        std::cerr << "dimensions and repeats must be > 0\n";
        return 2;
    }

    std::mt19937 rng(0x0BADC0DEU);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> w(outputs * features), x(batch * features);
    for (auto& v : w) v = dist(rng);
    for (auto& v : x) v = dist(rng);

    volatile double checksum = 0.0;
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t r = 0; r < repeats; ++r) {
        const auto y = omni::maxplus_linear(w, x, {batch, outputs, features});
        for (float v : y) checksum += static_cast<double>(v);
    }
    const auto stop = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    const double avg_ms = total_ms / static_cast<double>(repeats);
    const double ops = static_cast<double>(batch) * static_cast<double>(outputs)
                     * static_cast<double>(features);
    std::cout << "backend=cpu_reference\nseed=0x0BADC0DE\n"
              << "batch=" << batch << " outputs=" << outputs
              << " features=" << features << " repeats=" << repeats << '\n'
              << std::fixed << std::setprecision(6)
              << "avg_ms=" << avg_ms << '\n'
              << "candidate_evaluations_per_second=" << (ops / (avg_ms / 1000.0)) << '\n'
              << "checksum=" << std::setprecision(9) << checksum << '\n';
}
