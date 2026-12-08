#include "omni/maxplus.hpp"
#include "omni/maxplus_cuda.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    try {
        constexpr std::size_t B=5, O=7, K=13;
        std::mt19937 rng(0x0BADC0DEU);
        std::uniform_real_distribution<float> dist(-10.0F, 10.0F);
        std::vector<float> w(O*K), x(B*K), gpu(B*O);
        for (auto& v:w) v=dist(rng);
        for (auto& v:x) v=dist(rng);
        const auto cpu=omni::maxplus_linear(w,x,{B,O,K});
        omni::maxplus_linear_cuda(w.data(),x.data(),gpu.data(),B,O,K);
        for (std::size_t i=0;i<cpu.size();++i)
            if (std::fabs(cpu[i]-gpu[i]) > 1.0e-5F)
                throw std::runtime_error("CPU/CUDA mismatch at index "+std::to_string(i));
        std::cout << "PASS: CUDA matches CPU reference (" << cpu.size() << " outputs)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n'; return 1;
    }
}
