# OMNI Inference Engine — reproducible Max-Plus kernel baseline

**Status:** v0.2.0 — CPU reference and tests verified; CUDA backend and parity test implemented but not yet validated on a CUDA toolchain/GPU.

This repository isolates one precisely specified operator from the OMNI research direction:

\[
Y_{b,i}=\max_{0\le j<K}(W_{i,j}+X_{b,j})
\]

Shapes:
- `W`: `[outputs, features]`, row-major
- `X`: `[batch, features]`, row-major
- `Y`: `[batch, outputs]`, row-major

This is a Max-Plus (tropical) matrix application. It is **not** a complete language model, transformer, or claim of improved reasoning. The purpose of v0.1 is a trustworthy CPU oracle, deterministic tests, and a benchmark harness before optimizing.

## Requirements

- CMake >= 3.18
- C++17 compiler (GCC or Clang)
- Optional CUDA build: NVIDIA CUDA Toolkit with support for `sm_61` (Pascal / GTX 1070 Ti)

## Reproducible CPU build

```bash
./scripts/run_all.sh
```

Equivalent manual commands:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOMNI_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/omni_bench 64 256 256 20
```

The benchmark uses a fixed PRNG seed (`0x0BADC0DE`). It reports average wall-clock time and a checksum. Compare runs only on the same host, compiler, build type, and power/thermal conditions.

## Optional CUDA compilation

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DOMNI_ENABLE_CUDA=ON
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
```

CMake targets `sm_61`. The CUDA function currently copies inputs to the GPU and output back for each call; this is a correctness-first baseline, not a performance design. CUDA compilation and runtime correctness must be verified on a machine with a supported NVIDIA driver/toolkit and a Pascal GPU.

## Correctness contract

- All dimensions must be nonzero.
- Buffer sizes must match the declared shapes exactly.
- Inputs must be finite; NaN and infinity are rejected by the CPU reference.
- CPU tests cover a hand-computed example, deterministic repeatability, and invalid inputs/shapes.
- When CUDA is enabled, CTest also builds and runs a seeded CPU-vs-CUDA parity test. This test is implemented but has not been run in the current environment.

## Reproducibility record

Record at least:

```bash
uname -a
cmake --version
g++ --version
./build/omni_tests
./build/omni_bench 64 256 256 20
```

For CUDA runs also record `nvidia-smi`, `nvcc --version`, driver version, GPU model, and the exact command.

## Roadmap

1. **v0.1:** CPU oracle, deterministic tests, benchmark, optional CUDA kernel source.
2. **v0.3:** persistent device-buffer API to avoid allocation and host/device copies on every call.
3. **v0.4:** Rust runtime wrapper with a stable C ABI; test ownership and error propagation.
4. **v0.5:** profiling, tiled kernels, and benchmark comparisons against a clearly defined baseline.

No speedup claim is valid until measured on the target hardware against a named baseline.
