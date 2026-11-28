---
name: slang-aot
description: >-
  Velri Khronos Slang AOT kernel authoring, optimization, and debugging guide for both
  CPU (LLVM IR -> Clang / host-object-code) and Vulkan 1.3 (SPIR-V 1.6 + spirv-val).
  Use when writing, optimizing, or debugging any `.slang` kernel in `velri-lib`.
---

# Velri Slang AOT Kernel Guide

## 1. Where Slang Files Live
- **Portable shared math ONLY:** `velri-lib/src/math/slang/` (`numeric.slang`, `activations.slang`, `epilogue.slang`, `key_iter.slang`, `reductions.slang`). Must remain 100% hardware-agnostic (no `CoopMat`, `WaveActive`, `groupshared`, `_cpu`, `vk_`).
- **Backend-specific kernels:** `velri-lib/src/backend/<name>/kernels/` (required pure MatOps at the root; optional subgraph fusions such as FlashAttention/Split-KV SDPA and fused decode projections under `kernels/fused/`). Import shared math via `-I .../src/math/slang`.
- **Zero runtime compiler:** all `.slang` files compile strictly AOT at build time via `slangc`.

## 2. Vulkan 1.3 / SPIR-V 1.6 (`slangc -target spirv -profile spirv_1_6 -fvk-use-c-layout -O3`)
- **Validation mandatory:** run `spirv-val --target-env vulkan1.3 <file.spv>` on every emitted SPIR-V module.
- **C-layout alignment pitfall:** under `-fvk-use-c-layout`, Slang defaults BDA loads/stores to `Aligned 4` (`4× LDG.32`). Always use `load_a16` / `store_a16` from `vk_common.slang` for aligned 16-byte accesses (`LDG.128`/`STG.128`).
- **Reflection ABI:** every production Vulkan shader emits `-reflection-json` consumed by `vk_abi.cmake` to auto-generate push-constant structs + `static_assert` size/offset checks. Keep push-constant structs `<= 128 B`.
- **Occupancy & register cliffs (NVIDIA SM89/SM120):**
  - 256-thread WG: `<= 40 regs` = 6 WGs/SM (100% occupancy); `44–48 regs` drops to 5 WGs/SM (83%); `64 regs` drops to 4 WGs/SM (66%).
  - For memory-bound decode GEMV/fused norms, issuing initial `LDG.128` weight prefetches *before* RMSNorm/quant barriers hides cold GDDR7 latency (`-5 ms` end-to-end on TinyLlama `tg64`), even if the compiler uses small SMEM spill.
  - For FlashAttention FA2 prefill, alias `s_scores` with `s_prob`/`s_prob_lo` in a single `groupshared` scratch array to stay `< 20 KiB` SMEM (`2 WGs/SM`, `0 B` spill).
  - For `CoopMat` (`SPV_KHR_cooperative_matrix`), gate `> 32 KiB` SMEM kernels (e.g. `BK=128` `128×128`) on `VK_CAP_SHARED_48K`, and use `vk_splitk_reduce_w8a8` (exact `int4` partial accumulation) to preserve bit-exact INT8 determinism.
- **Avoid Slang `E41035` warnings:** unconditionally initialize local variables/arrays before branching on compile-time `let` specialization booleans.

## 3. CPU AOT (`LLVM_IR -> Clang` primary, `host-object-code` fallback)
- **Export ABI:** mark C-callable entry points `[DllExport] export __extern_cpp`.
- **Target-neutral LLVM IR:** compile with `slangc -target llvm-ir -O0 -fp-mode fast`, strip host `target datalayout`/`target triple` via `strip_ll_target.cmake`, then compile `.ll` → `.o` with CMake's Clang (`-O3 -ffast-math -fno-math-errno`) per ISA variant (`base`, `avx2`, `avx512`, `aarch64`, `riscv64`).
- **LLVM vectorization rules:**
  - Use `select(v > m, v, m)` instead of scalar `max()`/`?:` to prevent `vucomiss` and unlock ZMM `vmaxps`.
  - Use `IElement::load4F32Aligned` + 8×8 `Ptr<float4>` transposes in `pack_b` to eliminate `vgather`/`vscatter`.
  - Read native `F32`/`F64` `A` directly without copying into stack buffers (prevents LLVM `LoopIdiomRecognize` emitting `call memcpy`).
  - Avoid `BFloat16` LLVM native type (`slang-llvm` unsupported); use bit-shift `ElemBF16` (`uint16_t`).
  - For `base` profile without mandatory F16C/fcvt, define `-DVELRI_SOFT_F16=1` to avoid `__extendhfsf2` libcalls.
  - For `vpdpbusd` auto-vectorization via `slangc -target cpp -> g++` or `llvm-ir -> clang`, narrow exact `int8 * uint8` products (`[-32640, 32385]`) via `uint(int(int16_t(a * b)))` and keep the 64-byte-aligned inner loop separate from scalar tails.

## 4. Cleanup Discipline
- Never leave dead or superseded `.slang` entry points in the tree. When a new kernel beats and covers an older kernel's shapes/capabilities, remove the older kernel and its pipeline enum in the same change.
