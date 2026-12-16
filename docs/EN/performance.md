# Performance Measurement Methodology

[Русский](../RU/performance.md)

This document sets uniform benchmarking rules across `Velri` and `Velri-lib` so kernel and end-to-end comparisons (across **CPU** ISA profiles, **Vulkan** SPIR-V shaders, EXL3 quantized paths, and external baselines) remain honest and reproducible.

**What works today:** `velri-lib/` ships `bench_cpu` (multi-ISA C23 CPU over `velri_pool`, calibrating physical-core pinned STREAM Read/Copy, FP32/FP64 FMA, BF16 VNNI, and INT8 VNNI ceilings) and `bench_vulkan` (GLSL 460 → SPIR-V 1.6 when `vulkan` is in `-DVELRI_BACKENDS`, calibrating VRAM Read/Copy, FP32, and CoopMat F16/BF16/INT8 ceilings; see [kernels.md](../../velri-lib/docs/EN/kernels.md)), while root `Velri` ships `bench_session --roofline`, `bench_exl3` (dense/MoE EXL3 kernel roofline), and `profile_session` (`-DVELRI_BUILD_PROFILER=ON`) for per-op Vulkan GPU timestamp and CPU dispatch breakdowns.

---

## 1. Three Measurement Levels

Every reported figure explicitly states its level:
1. **Microkernel** on pre-prepared buffers (excluding thread-pool dispatch).
2. **Full operation call**, including argument validation, dispatch selection, pool or GPU queue submission, and completion wait.
3. **Model step / live server**, covering all layer operations, cross-device transfers, disk-streamed lookups, and state updates (`decode` tok/s & ms/tok, `prefill` tok/s & TFLOPS, TTFT, planned vs. live `nvidia-smi` VRAM).

Speeding up an isolated microkernel does not prove an end-to-end model speedup.

### Cold start, cache, and DRAM
- Cold loading, weight packing, and `VkPipeline` creation are timed separately; steady-state measurements record their warmup scheme.
- Re-reading one matrix from L2/L3 (cached GEMV) and streaming distinct matrices from DRAM (streaming GEMV, e.g., weight rings in `bench_cpu` / `bench_vulkan`) are distinct regimes and are always labeled explicitly.

---

## 2. Units and Ceiling References

For dense `GEMM` / `GEMV` with input `[N, K]` and weights `[M, K]`:

```text
TFLOPS (or TOPS for INT8) = 2 * N * M * K / seconds / 1e12
```

- Only useful arithmetic operations enter the numerator (zero padding, packing, and transfers never inflate FLOP/OP counts, even though their time is included in full-call timing).
- `GB/s` figures always state whether they count logical weight bytes (`weight_bytes / seconds / 1e9`) or measured hardware traffic at a specific memory level.
- **Conditional references rather than "absolute ceilings":** peak compute estimates depend on active cores, ISA width, dtype, and **sustained clock under the measured workload**. Ratios to such numbers are labeled as **fraction of a reference ceiling** (theoretical, conditional, or measured).

---

## 3. Profiling Before Optimizing

- On CPU, separately inspect call setup, task publication, worker wake-up, arithmetic, and completion wait.
- On Vulkan, separately measure GPU execution (via compute queue timestamp queries with `profile_session`), CPU waits, copies, and pipeline creation.
- Profilers, sanitizers, and Vulkan validation layers distort timings: always confirm wins with a clean Release run without them.
- State a falsifiable hypothesis before editing code (VRAM overflow / driver PCIe swap, repeated packing, scratch bloat, tile imbalance, register spilling).

---

## 4. Comparison Tables and Reproducibility

Every comparison table records:
- source revision/hash, compiler (`clang`/`gcc`/`glslc`/`glslangValidator`), and flags;
- CPU/GPU, driver, ISA, worker count, and `affinity` policy;
- exact dimensions (`rows`, `M`, `K`), `dtype` / quantization (`bpw`), context size (`max_ctx`), `prefill-chunk-size`, KV precision, storage placement (`vram`/`ram`/`disk`), warmup, and iteration count;
- median and spread (`min`/`p50`/`p99`/`max`), including regressions;
- **numerical contract and verification status** (tolerances against independent C23 / PyTorch references; exact/bitwise checks for integer kernels);
- interleaved execution (AB/BA) rather than cherry-picking best runs across separate sessions.

QEMU emulation (ARM64, RISC-V, x86 dispatch) establishes compilation and correctness only, never physical hardware performance.
