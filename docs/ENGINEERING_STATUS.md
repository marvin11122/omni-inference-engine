# Engineering status — OMNI v0.2.0

## Implemented
- C++17 CPU reference for `Y[b,i] = max_j(W[i,j] + X[b,j])`.
- Shape and element-count overflow checks in the CPU reference.
- Deterministic unit tests for a hand-computed case, seeded repeatability, and invalid dimensions/buffers/non-finite inputs.
- Fixed-seed CPU benchmark with checksum.
- Optional CUDA implementation for compute capability 6.1, with host-side shape/byte overflow checks, finite-input checks, CUDA error propagation, and RAII cleanup.
- Optional CPU-vs-CUDA parity test registered with CTest when CUDA is enabled.

## Verified in this build environment
- GCC 14.2 and CMake Release build: PASS.
- CPU CTest: 1/1 test executable passed; 3 test groups.
- CPU benchmark executed successfully. Example run: `64 256 256 20`; checksum `604106.681706905`. Timing is host/environment-specific and is not a speedup claim.

## Not verified here
- CUDA compilation, device execution, and CPU/GPU parity: no `nvcc` or NVIDIA device available in this environment.
- Rust wrapper / runtime: not part of this release.
- Transformer/model inference, token generation, training, or quality improvements: not implemented.

## Release gate for CUDA
On the target host, install a CUDA toolkit/driver combination that supports Pascal, then run:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DOMNI_ENABLE_CUDA=ON
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
```

A release may claim CUDA support only after `omni_cuda_tests` passes on the actual target GPU and the exact driver/toolkit/compiler versions are recorded.
