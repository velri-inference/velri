# Velri & Velri-lib Architecture Rules (Mandatory)

Every change in this repository MUST obey these hard boundaries. They are enforced automatically by `tools/check_architecture.py` in `ctest` and by zero-backend / minimal-MatOps CI builds.

## 1. Strict Layer Hierarchy (Top → Bottom Only)
- **Apps** (`apps/`): talk **only** to public `include/velri/velri.h`. Never include `src/*` or `<velri_lib/*>`.
- **Velri Engine** (`src/{json,config,formats,models,runtime}/`): talks **only** to public `velri-lib/include/velri_lib/*`. Zero backend names (`"cpu"`, `"vulkan"`, `"metal"`, `"cuda"`), zero backend config structs, zero `VELRI_CORE_HAS_*` or `VELRI_PLAN_PACK_CPU_*`. Exception: format plugins under `src/formats/` may include optional brick extension headers (`<velri_lib/backend_*_ext.h>`) strictly inside a matching `#if ... __has_include(<same header>)` guard so deleting any backend brick leaves zero broken includes.
- **Velri-lib Blocks & Layers** (`velri-lib/src/{blocks,layers}/`): **100% backend-agnostic and model-agnostic.** Every atomic block (`Attention`, `MLP`/`GatedMLP`, `Norm`, `Embedding`, `LMHead`) MUST be composed purely from `ops/` MatOps (with optional semantic region tags like `VELRI_REGION_SDPA`). Zero backend flags (no `allow_f16_matmul`, no `vulkan`, no `cpu`).
- **Velri-lib Core** (`velri-lib/src/{platform,core,ops,graph,plan,runtime}/`): **zero** `#ifdef VELRI_CORE_HAS_*`, **zero** hardcoded backend vtables, **zero** secret side-vtables (`velri_device_hooks` is forbidden). Must compile and pass `test_core_contract` with `-DVELRI_BACKENDS=""`.
- **Velri-lib Shared Math** (`velri-lib/src/math/slang/`): portable hardware-agnostic Slang primitives only (`IElement`, `IActivation`, `IEpilogue`, `key_iter`, generic reductions). Forbidden: `CoopMat`, `WaveActive`, `groupshared`, `_cpu`, `vk_`, ISA intrinsics.

## 2. `ops/` = Pure Mathematical Operations (MatOps) + Sanctioned `VELRI_OP_CUSTOM`
- `velri_op_kind` and `velri-lib/src/ops/` contain **only** the 15 pure MatOps (`LINEAR`, `BATCHED_MATMUL`, `RMSNORM`, `LAYERNORM`, `ROPE`, `ACTIVATION`, `SOFTMAX`, `MASK`, `VEC_AXPBY`, `VEC_MUL`, `FWHT`, `QUANTIZE_ROW`, `GATHER`, `SLICE_READ`, `SLICE_WRITE`) plus `VELRI_OP_CUSTOM` (the sanctioned opaque extension op registered via `ext_op.h` and implemented by per-backend providers; core treats it as an opaque node).
- **NEVER** add composite/model blocks (`ATTENTION`, `FLASH_ATTENTION`, `GATED_MLP`, `FUSED_ADD_RMSNORM`) or backend precision flags to `velri_op_kind`.
- High-speed fused execution (FlashAttention, Split-KV, fused W8A8 decode projections) lives **exclusively inside each backend brick** via optional `velri_backend_vtable.prepare_region` / batch lowering — never inside `ops/`, `blocks/`, or `core/`.

## 3. Symmetric Lego-Brick Backends (`velri-lib/src/backend/<name>/`)
- Every backend is a self-contained directory toggled by `-DVELRI_BACKENDS="..."`. Deleting `src/backend/<name>/` MUST leave zero broken includes or symbols anywhere else.
- Every backend MUST follow the identical canonical layout:
  `CMakeLists.txt`, `backend.h`, `device.c`, `memory.c`, `pipeline.c`, `lowering.c`, `dispatch.c`, `kernels/`.
- Backends MUST NOT `#include` files from another backend (`src/backend/<A>/` ↛ `src/backend/<B>/`).
- Backend-specific settings are passed generically as `(backend_name, key, value)` options and parsed/validated solely in `src/backend/<name>/device.c`.

## 4. Plug-In Weight Formats (`src/formats/<name>/`)
- **One directory per format:** adding a weight container format (e.g. GGUF, safetensors) means adding one self-contained directory `src/formats/<name>/` (or `tests/formats/<name>/` for test-only formats, linked strictly into the separate `velri_test_formats` test library and NEVER into `velri_engine`/apps) with **zero edits anywhere else**. CMake auto-discovers formats into generated `formats.h`, excludes `test_*.c` from auto-globs, and includes optional per-format `format.cmake` (for custom kernel/shader rules) and `tests.cmake`.
- **Canonical HuggingFace tensor names:** model architectures (`src/models/arch/`) use canonical HuggingFace tensor names (`model.layers.N.self_attn.q_proj.weight`, etc.) exclusively. Each format maps its native names to canonical names inside the format (`canonical_name`, `find_tensor`, `tensor_at`, `detect_from_tensors`).
- **Typed metadata & typed tokenizer source:** formats supply typed model descriptors via `read_desc` and typed tokenizer data via `velri_format_metadata.tokenizer_source` (`velri_tokenizer_source`: vocab entries with added/special/strip flags, explicit BPE merges, special IDs, pre-tokenizer/decoder kind, chat template). BPE requires explicit merges (no token scores/ranks). HuggingFace `tokenizer.json` parsing is one producer of that typed source.
- **Mandatory pure-MatOp fallback for `VELRI_OP_CUSTOM`:** every format-specific `VELRI_OP_CUSTOM` path MUST have a pure-MatOp fallback (`LINEAR` / `GATHER` / `FWHT`, with load/bind-time dequantization via `materialize_weight`) when any consumer compute device lacks a provider (probed via `velri_format_device_supports_graph`; one representation per weight across all sharing plans). Never return `UNSUPPORTED` solely because a custom provider is absent. Fallback materializes dense F32 (`4 B/elem`, ~8–16× VTQ size) per program per store device plus peak host staging equal to the largest tensor on off-host uploads; the runtime does not call `release_host_pages` after materialization — `materialize_weight` MAY evict its own clean quantized source mmap pages immediately after dequantizing (VTQ does so via `release_host_pages`; otherwise those pages stay mapped until teardown).

## 5. Code & Kernel Hygiene
- **C23 strict:** `-std=c23 -Wall -Wextra -Wpedantic -Werror -fno-fast-math`; zero warnings on Clang Release and GCC Debug + ASan/UBSan.
- **Zero hot-path heap/device allocations (`0 B`)** during `velri_slot_run` / `velri_session_step`.
- **No dead/superseded kernels:** every `.c` and `.slang` file in `src/` must be actively compiled/imported. When a new kernel strictly supersedes an older one, delete the old variant in the same change.
- **No touching unrelated user/workspace files:** preserve `.vscode/`, `build-vscode/`, `models/`, `external/`, and never commit/push without explicit confirmation.
