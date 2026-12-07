---
name: velri-architecture
description: >-
  Velri and Velri-lib architectural blueprint, canonical Lego-brick backend template,
  pure MatOps vs backend-agnostic atomic blocks rules, and architectural verification steps.
  Use when adding a new backend, model block, MatOp, weight format, or refactoring modules.
---

# Velri & Velri-lib Architecture Runbook

## 1. Layer Boundaries
1. **Velri Apps (`apps/`):** depend ONLY on `include/velri/velri.h` (never `src/*` or `velri_lib/*`).
2. **Velri Engine (`src/{blocks,json,config,formats,models,runtime}/`):** depends ONLY on `velri-lib/include/velri_lib/`. Never hardcodes `"cpu"` / `"vulkan"` or backend-specific config structs. Exception: format plugins under `src/formats/` may include optional brick extension headers (`<velri_lib/backend_*_ext.h>`) strictly inside a matching `#if ... __has_include(<same header>)` guard so deleting any backend brick leaves zero broken includes.
3. **Velri Engine Blocks (`src/blocks/`):** engine-internal (`src/blocks/blocks.h`, never in `include/velri/`), 100% backend-agnostic and model-agnostic reusable blocks (`norm`, `embedding`, `attention`, `mlp`, `lm_head`, `pre_norm`), named manifest, scope/layer placement builder (`velri_model_builder`), KV-cache sizing, and format hooks — built solely from public `velri-lib` MatOps + 9 semantic region emitters (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`).
4. **Velri-lib Core (`velri-lib/src/{platform,core,ops,graph,plan,runtime}/`):** graph + backends only (zero model concepts: no `src/blocks/`, no `src/layers/`, no tensor names, no scopes/manifest/format hooks). Device-agnostic Graph IR (with strictly nested hierarchical regions), `velri_lib/builder.h` graph builder + 9 semantic region emitters (`velri_region_sdpa`, `velri_region_add_rmsnorm`, `velri_region_norm_quant`, `velri_region_gated_act`, `velri_region_multi_linear`, `velri_region_rope_qk`, `velri_region_qkv_proj`, `velri_region_gated_mlp`, `velri_region_linear_residual`), MatOp validator, Backend Registry, Planner (runs optional backend hierarchical region lowering *before* liveness scratch allocation and region weight packing via `describe_region_weight_pack`), and Executor.
5. **Velri-lib Backends (`velri-lib/src/backend/<name>/`):** self-contained Lego bricks implementing `velri_backend_vtable` (Contract v6).
6. **Velri-lib Shared Math (`velri-lib/src/math/`):** hardware-agnostic cross-language (C23 + GLSL 460) math constants (`math_constants.h`).

## 2. How to Add a New Backend Brick (e.g. `metal`, `cuda`, `webgpu`)
1. Create `velri-lib/src/backend/<name>/` with the **exact canonical layout**:
   - `CMakeLists.txt` — adds backend sources and kernel build rules to `VELRI_BACKEND_SOURCES` / `VELRI_BACKEND_INCLUDES`, and registers getter `velri_backend_<name>_vtable`.
   - `backend.h` — private device/buffer/prepared structs.
   - `device.c` — `enumerate_devices`, `validate_option`, `open_device`, `query_caps` (reporting `velri_backend_tier` `T0`/`T1`/`T2` and `supported_regions_mask`, where a set bit means at least one instance of that region kind lowers natively and `query_region` decides per instance), `close_device`, and exported `velri_backend_<name>_vtable()`.
   - `memory.c` — `alloc(arena_kind)`, `free`, `copy_to_ram`, `copy_from_ram`, optional `zero_mem`, optional `describe_weight_pack` / `describe_region_weight_pack` / `pack_weight`.
   - `pipeline.c` — kernel/pipeline initialization, `query_operation`, optional `prepare_op`/`destroy_prepared_op`.
   - `lowering.c` — optional `query_region` / `prepare_region` (lowering any subset of the 9 semantic regions: `SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`, with automatic outer→inner→MatOp fallback) and batch fusion.
   - `dispatch.c` — `submit`, optional `submit_batch`, `wait`/`destroy_completion`, optional `capture_graph`/`replay_graph`.
   - `kernels/` — required pure MatOp kernels (native multi-ISA C23 `.c` for CPU, GLSL 460 `.comp`/`.glsl` -> SPIR-V 1.6 for Vulkan) sharing `velri-lib/src/math/math_constants.h`, plus optional `kernels/fused/` for subgraph fusions (FlashAttention/Split-KV SDPA, fused decode projections).
2. Enable it with `-DVELRI_BACKENDS="cpu;<name>"` (or `-DVELRI_BACKENDS="<name>"`).
3. **Zero edits required** in `velri-lib/src/core/`, `ops/`, `graph/`, `plan/`, `runtime/`, or upper `Velri/` (including `src/blocks/`).
4. Implement the 15 pure MatOps first (`VELRI_BACKEND_TIER_0`, plus optional `VELRI_OP_CUSTOM` extension provider support via `ext_op.h`, which core treats as an opaque node): every atomic block (`Attention`, `MLP`, `Norm`, `PreNormLayer`) and every model will immediately run end-to-end. Add `query_region` / `prepare_region` (`TIER_1`/`TIER_2`) and fusion optimizations in `lowering.c` afterward.

## 3. How to Add a New Atomic Block or Model
- **Region emitter (`velri-lib/src/graph/regions.c` + `velri-lib/include/velri_lib/builder.h`):** if a backend can profitably fuse a reusable MatOp subgraph (like SDPA), expose a `velri_region_*` emitter in `velri-lib` that emits the reference MatOp sequence wrapped with `velri_graph_add_region`. Engine blocks call it; backends fuse it; library conformance tests exercise it directly — and it MUST execute identically when `prepare_region` returns `VELRI_ERR_UNSUPPORTED`.
- **Atomic block (`src/blocks/` + `src/blocks/blocks.h`):** engine-internal; compose purely from public `velri_b_*` MatOps / `velri_region_*` emitters and `velri_mb_*` placement/manifest helpers. Use only own headers, C stdlib, or public `velri_lib/*` headers; zero backend names or precision flags.
- **Model architecture (`src/models/arch/<family>.c`):** add one C file implementing `build_graph` using `src/blocks/blocks.h` and `src/models/layers.h`; CMake auto-discovers it into `arch_registry`.
- **Weight format (`src/formats/<name>/`):** a format is ONE self-contained directory (or `tests/formats/<name>/` for test-only formats) with **zero edits outside that directory**:
  1. **Auto-discovery:** export `const velri_format_vtable *velri_format_<name>_vtable(void)` (`probe`, `open`, `read_desc`, `find_tensor`, `close`, plus optional `canonical_name`, `tensor_count`, `tensor_at`, `read_metadata`, `stream_tensor`, `attach_builder`, `materialize_weight`). CMake discovers production formats from `src/formats/*/` into `velri_engine`, discovers test-only formats from `tests/formats/*/` into a separate `velri_test_formats` library (never linked by `velri_engine`/apps), includes optional `format.cmake` (for per-format SPIR-V/ISA rules; otherwise auto-globs `*.c` excluding `test_*.c`), and includes optional `tests.cmake` when `BUILD_TESTING=ON`.
  2. **Canonical HF tensor names:** map native container names to canonical HuggingFace names (`model.layers.N.self_attn.q_proj.weight`, etc.) inside the format so architectures and `detect_from_tensors` remain format-agnostic (see contract in `src/formats/format.h`).
  3. **Typed metadata & tokenizer source:** return a typed `velri_model_desc` from `read_desc` and supply a typed `velri_tokenizer_source` via `velri_format_metadata.tokenizer_source` (zero JSON required; BPE requires explicit merges, no token scores/ranks; HF `tokenizer.json` is parsed into the same typed source).
  4. **Mandatory pure-MatOp fallback for `VELRI_OP_CUSTOM`:** probe per-device provider support via `velri_format_device_supports_graph` (propagating non-`UNSUPPORTED` errors); enforce one representation per weight across all consumer devices/plans; fall back to pure MatOps (`LINEAR` / `GATHER` / `FWHT`) + `materialize_weight` whenever any consumer device lacks a provider so every model runs on every backend without `UNSUPPORTED`. Fallback expands each quantized weight to dense F32 (`4 B/elem`, ~8–16× VTQ size) per program per store device plus peak off-host staging equal to the largest tensor; the runtime does not call `release_host_pages` after materialization — `materialize_weight` MAY advise OS eviction of its own clean quantized source mmap pages immediately after dequantizing (VTQ does so via `release_host_pages`; otherwise those pages stay mapped until teardown).

## 4. Mandatory Verification Commands
- Architecture check: `python3 tools/check_architecture.py` (also runs in `ctest`).
- Backend conformance suite: `test_conformance` (`backend_conformance` in `ctest`), verifying MatOps, all region emitters, native region collapse, and declared `tier` / `supported_regions_mask` across built backends and `minimal_matops`.
- Lego build matrix:
  - `-DVELRI_BACKENDS=""` (core + `test_core_contract` + `minimal_matops_backend`)
  - `-DVELRI_BACKENDS="cpu"`
  - `-DVELRI_BACKENDS="vulkan"`
  - `-DVELRI_BACKENDS="cpu;vulkan"`
- Compilers: Clang Release + `-Werror` AND GCC Debug + ASan/UBSan + `-Werror`.
