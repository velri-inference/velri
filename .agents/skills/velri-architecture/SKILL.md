---
name: velri-architecture
description: >-
  Velri and Velri-lib architectural blueprint, canonical Lego-brick backend template,
  pure MatOps vs backend-agnostic atomic blocks rules, and architectural verification steps.
  Use when adding a new backend, model block, MatOp, weight format, or refactoring modules.
---

# Velri & Velri-lib Architecture Runbook

## 1. Layer Boundaries
1. **Velri Apps (`apps/`):** depend ONLY on `include/velri/velri.h`.
2. **Velri Engine (`src/{json,config,formats,models,runtime}/`):** depends ONLY on `velri-lib/include/velri_lib/`. Never hardcodes `"cpu"` / `"vulkan"` or backend-specific config structs. Exception: format plugins under `src/formats/` may include optional brick extension headers (`<velri_lib/backend_*_ext.h>`) strictly inside a matching `#if ... __has_include(<same header>)` guard so deleting any backend brick leaves zero broken includes.
3. **Velri-lib Blocks (`velri-lib/src/{blocks,layers}/`):** 100% backend-agnostic atomic blocks built solely from `ops/` MatOps (+ optional semantic region tags).
4. **Velri-lib Core (`velri-lib/src/{platform,core,ops,graph,plan,runtime}/`):** device-agnostic Graph IR, MatOp validator, Backend Registry, Planner (runs optional backend region lowering *before* liveness scratch allocation), and Executor.
5. **Velri-lib Backends (`velri-lib/src/backend/<name>/`):** self-contained Lego bricks implementing `velri_backend_vtable` (Contract v4).
6. **Velri-lib Shared Math (`velri-lib/src/math/slang/`):** hardware-agnostic Slang math building blocks.

## 2. How to Add a New Backend Brick (e.g. `metal`, `cuda`, `webgpu`)
1. Create `velri-lib/src/backend/<name>/` with the **exact canonical layout**:
   - `CMakeLists.txt` — adds backend sources and kernel build rules to `VELRI_BACKEND_SOURCES` / `VELRI_BACKEND_INCLUDES`, and registers getter `velri_backend_<name>_vtable`.
   - `backend.h` — private device/buffer/prepared structs.
   - `device.c` — `enumerate_devices`, `validate_option`, `open_device`, `query_caps`, `close_device`, and exported `velri_backend_<name>_vtable()`.
   - `memory.c` — `alloc(arena_kind)`, `free`, `copy_to_ram`, `copy_from_ram`, optional `zero_mem`, optional `describe_weight_pack`/`pack_weight`.
   - `pipeline.c` — kernel/pipeline initialization, `query_operation`, optional `prepare_op`/`destroy_prepared_op`.
   - `lowering.c` — optional `prepare_region` (e.g. lowering `VELRI_REGION_SDPA` to FlashAttention/Split-KV) and batch fusion.
   - `dispatch.c` — `submit`, optional `submit_batch`, `wait`/`destroy_completion`, optional `capture_graph`/`replay_graph`.
   - `kernels/` — required pure MatOp `.slang` (or native) kernels importing `velri-lib/src/math/slang/`, plus optional `kernels/fused/` for subgraph fusions (FlashAttention/Split-KV SDPA, fused decode projections).
2. Enable it with `-DVELRI_BACKENDS="cpu;<name>"` (or `-DVELRI_BACKENDS="<name>"`).
3. **Zero edits required** in `velri-lib/src/core/`, `ops/`, `graph/`, `blocks/`, `plan/`, `runtime/`, or upper `Velri/`.
4. Implement the 15 pure MatOps first (plus optional `VELRI_OP_CUSTOM` extension provider support via `ext_op.h`, which core treats as an opaque node): every atomic block (`Attention`, `MLP`, `Norm`, `PreNormLayer`) and every model will immediately run end-to-end. Add `prepare_region` / fusion optimizations in `lowering.c` afterward.

## 3. How to Add a New Atomic Block or Model
- **Atomic block (`velri-lib/src/blocks/`):** compose purely from `velri_b_*` MatOps builders. If a backend can profitably fuse the subgraph (like `Attention`), wrap the MatOp sequence with `velri_graph_add_region` — the block MUST still execute identically when `prepare_region` returns `VELRI_ERR_UNSUPPORTED`.
- **Model architecture (`src/models/arch/<family>.c`):** add one C file implementing `build_graph` using `velri-lib` blocks; CMake auto-discovers it into `arch_registry`.
- **Weight format (`src/formats/<fmt>.c`):** implement `velri_format_vtable` (`probe`, `open`, `read_desc`, `find_tensor`, `close`) and register in `format_registry.c`.

## 4. Mandatory Verification Commands
- Architecture check: `python3 tools/check_architecture.py` (also runs in `ctest`).
- Lego build matrix:
  - `-DVELRI_BACKENDS=""` (core + `test_core_contract` + `minimal_matops_backend`)
  - `-DVELRI_BACKENDS="cpu"`
  - `-DVELRI_BACKENDS="vulkan"`
  - `-DVELRI_BACKENDS="cpu;vulkan"`
- Compilers: Clang Release + `-Werror` AND GCC Debug + ASan/UBSan + `-Werror`.
