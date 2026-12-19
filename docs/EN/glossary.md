# Velri Glossary

[Русский](../RU/glossary.md)

Concise reference of terms specific to Velri, `velri-lib`, kernels, and model architectures.

---

## Architecture and API

- **`Velri-lib`** — standalone C23 computation library (`VelriLib::velri`, `v0.7.0`) in `velri-lib/`. Owns tensors, storage, operation/region graphs, liveness planner, and CPU/Vulkan backends (zero model concepts).
- **`Context` / `Model` / `Program` / `Session` / `BatchEngine`** — opaque C23 handles in the engine (`include/velri/velri.h`):
  - `Context` — devices, shared CPU pool, and thread-local error state;
  - `Model` — metadata, weight container/bindings, and tokenizer data;
  - `Program` — validated immutable split decode/prefill execution plan (sharing weights & state);
  - `Session` — mutable per-sequence state (KV/GDN/conv/indexer) and execution slots;
  - `BatchEngine` — shared paged-KV block pool with LRU prefix caching and continuous batching.
- **`Storage` and `TensorView`** — separation between physical allocation (owner, device, alignment, lifetime) and data view (shape, `dtype`, offset, strides).
- **MatOps vs. Semantic Regions** — `velri-lib` has **20 pure MatOps** (+ `VELRI_OP_CUSTOM`) and **15 canonical semantic regions** (`SDPA`, `SPARSE_INDEX_TOPK`, `QKV_PROJ`, `STREAM_MIX`, etc.) that backends may optionally lower as fused kernels while always falling back cleanly to pure MatOps.
- **Preparation (`prepare`)** — one-time graph validation, AOT kernel selection, weight packing, pipeline creation, and liveness memory planning before generation (`0 B` hot-path allocations during steps).
- **UMA / UVA / ReBAR** — Unified Memory Architecture (shared physical RAM on iGPUs/Android) and direct GPU read access to host-pinned RAM (`ram:0` KV caches and `idx_k_pool` read directly by Vulkan shaders with zero host-to-device copy).

---

## Kernels, C23 SIMD, and Vulkan

- **Multi-ISA C23** — single-source C23 CPU kernels (`src/backend/cpu/kernels/*.c`) compiled per target profile (`base`, `avx2`, `avx512`, `aarch64`, `riscv64`) via portable compiler vector types (`__attribute__((vector_size(N)))`) and selected at runtime by CPUID.
- **GLSL 460 / SPIR-V 1.6 AOT** — compiling `.comp`/`.glsl` compute shaders to `.spv` on the build host via `glslc` or `glslangValidator` (+ `spirv-val --target-env vulkan1.3`); embedded as C arrays with zero runtime compiler dependency.
- **`CoopMat` (`VK_KHR_cooperative_matrix`)** — Vulkan/SPIR-V cooperative matrices executing subgroup-wide matrix multiply-accumulate on GPU tensor cores.
- **`freq_mode` RoPE** — on-the-fly rotary positional embedding using 12-bit exact split turns (`[2, half_rot]`) + `{attn_factor, pos_shift}` (`528 B` instead of `512 MiB` at `1M` context), accurate to `< 3e-5` up to `16M` tokens without hardware FMA.
- **EXL3** — ExLlamaV3 trellis weight quantization format (`2–8 bpw`, `H256` Hadamard rotation, multi-shard `.safetensors`), supported natively via the self-contained `src/formats/exl3/` plugin (CPU multi-ISA + 24 Vulkan shaders + `store: "disk"`).
- **`velri_pool`** — persistent physical-core-pinned CPU worker pool in `velri-lib` with pre-allocated per-worker scratch (`0 B` hot-path allocations).
- **FWHT (Fast Walsh-Hadamard Transform)** — normalized block Walsh-Hadamard rotation spreading coordinate outliers across blocks.
- **Guard pages** — inaccessible virtual-memory pages placed flush against test buffers to catch out-of-bounds reads/writes immediately.

---

## Model Architecture Mechanisms

- **K/V roles** — attention input roles that never mandate two distinct buffers (supports separate K/V, F16 KV, latent KV, derived keys, or recurrent state).
- **GDN (`GatedDeltaNet`)** — linear recurrent attention using a fixed-size state matrix and short causal convolution (`CONV1D` + `DELTA_RULE`) instead of a growing KV cache.
- **QSA (`Qwen Sparse Attention`)** — sparse attention with a lightweight compressed-key indexer (`idx_k_pool`, streamed in `O(1)` scratch via `VELRI_REGION_SPARSE_INDEX_TOPK`) selecting top-k KV blocks per token.
- **PLE (`Per-Layer Embeddings`)** — large per-layer n-gram embedding tables indexed by token ID, streamed directly from NVMe (`store: "disk"`, without allocating the full table in RAM/VRAM).
- **Hyper-Connections (`HC`)** — multi-stream residual architecture (4 parallel residual streams with `STREAM_MIX` and `STREAM_COMBINE`).
- **MTP (`Multi-Token Prediction`)** — auxiliary draft heads predicting future tokens for speculative decoding.
- **Trust-span tokenization (`velri_tokenize`)** — distinguishing trusted template markup from untrusted user/tool content so user text can never spoof special control tokens like `<|im_end|>`, `<think>`, or `<tool_call>`.
