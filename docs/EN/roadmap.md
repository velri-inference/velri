# Roadmap

[Русский](../RU/roadmap.md)

The goal is a verifiable, maintainable, fast native C23 LLM inference engine (zero Python, PyTorch, CUDA, LLVM, or runtime shader compilers) built on `velri-lib`, a library of composable pure MatOps + semantic regions with **CPU + Vulkan** as the built-in backends. Every change is verified for numerical accuracy, memory cost, architectural boundaries (`tools/check_architecture.py`), and measured performance.

**Kernel languages:** **C23 (CPU)** and **GLSL 460 → SPIR-V 1.6 (Vulkan)**.  
**Lego-brick invariant:** a compute backend is one directory `velri-lib/src/backend/<name>/`; a weight format is one directory `src/formats/<name>/`, with zero edits elsewhere.

---

## Completed Milestones

### Stages 0–6 *(Completed)* — `velri-lib` Core, Dual-Plan Engine, Tokenizer & Semantic Regions
- **Core & Backend Contract:** `Storage`/`TensorView`, K/V roles, liveness scratch planner, UMA-aware reporting, shared cross-plan WEIGHT/STATE arenas, persistent captured Vulkan decode graphs, FlashDecoding Split-KV, and modular `-DVELRI_BACKENDS` (`""`/`cpu`/`vulkan`/`cpu;vulkan`).
- **Engine & Apps:** cascading JSON placement, `GPT-2` / `Llama` / `Gemma` adapters, public C23 runtime (`Context`, `Model`, `Program`, `Session`, `BatchEngine`), KV prefix reuse (`O(delta)` session rewind + `O(1)` LRU paged-KV cache), UNIX CLI (`velri serve`, `velri inspect`), and zero-dependency OpenAI HTTP/SSE server (`apps/oai/`).
- **Spec-Compliant Pure-C23 Tokenizer (`src/tokenizer/`):** all 4 HF models (`BPE`, Viterbi `Unigram`, `WordPiece`, `WordLevel`), 13 normalizers, 11 pre-tokenizers, 10 decoders, SentencePiece `.model`, `tiktoken`, and HF `tokenizer.json` (vendored Oniguruma + utf8proc; `0` mismatches vs HF `tokenizers` across 40 tokenizers).
- **Semantic Regions & Backend Tiers:** hierarchical region lowering (`T0`/`T1`/`T2`), `test_conformance` against `minimal_matops`, strict `velri-lib` vs. engine split enforced by `tools/check_architecture.py`.

### Stages 7–10 *(Completed)* — Pure C23 CPU & GLSL 460 Vulkan + ≥90% Roofline
- Replaced Slang completely with **multi-ISA C23 CPU kernels** (`base`/`avx2`/`avx512`, `vdpbf16ps` BF16 up to `8.78 TFLOPS`, VNNI W8A8 up to `18.16 TOPS`) and **AOT GLSL 460 → SPIR-V 1.6 Vulkan shaders** (`vk_abi_types.h` single-source ABI, XOR-swizzled F32 GEMM `25.1 TFLOPS`, CoopMat F16/BF16 `86.8 TFLOPS`, INT8 `236.5 TOPS`, `790–800 GB/s` GEMV, ≥90% STREAM/GEMM end-to-end roofline on RTX 5070 Ti & Ryzen 9 9950X).

### Stage 11–12 *(Completed)* — `Qwen4` (`GDN` + `QSA` + `MoE` + `HC` + `PLE`), EXL3 Format & `1M`-Context Serving
- **20 pure MatOps + `VELRI_OP_CUSTOM` & 15 semantic regions:** added `CONV1D`, `DELTA_RULE` (decode + chunkwise WY prefill), `TOPK`, `INDEXED_LINEAR`, `AXIS_OP`, grouped `RMSNORM`, sparse `SDPA`/`MASK`, `STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM`, and streaming `O(1)` **`VELRI_REGION_SPARSE_INDEX_TOPK`**.
- **EXL3 multi-shard safetensors plugin (`src/formats/exl3/`):** full `2–8 bpw` trellis quantization (`H256` Hadamard), **24** GLSL 460 SPIR-V Vulkan CoopMat/decode shaders, multi-ISA C23 CPU kernels (`base`/`avx2`/`avx512`/`avx512vnni`), packed routed MoE, fused gated linear, quantized ring `embed_tokens`, on-demand **`store: "disk"`** row streaming (`exl3_embeddings.c` + `velri-lib/src/platform/rows.c`), and mandatory pure-MatOp fallback.
- **`1M`-Context VRAM Optimization & Runtime Defaults:**
  - Streaming `O(1)` `VELRI_REGION_SPARSE_INDEX_TOPK` (eliminates `O(chunk × max_blocks)` score scratch; adaptive Split-K for decode, `0 B` scratch for prefill).
  - F16 default KV cache (`16/16`) + F16 `idx_k_pool` + automatic `indexer.keys` → `kv-cache.store` inheritance (tiny `idx_conv_state` kept in VRAM).
  - On-the-fly FMA-free 12-bit exact `freq_mode` RoPE (`528 B` instead of `512 MiB` at `1M` ctx, verified `< 3e-5` across CPU, RTX 5070 Ti, and `llvmpipe` at `pos = 1,048,500`).
  - Default `prefill-chunk-size` raised `64 → 512`.
  - **Live result (`Qwen4-35B-A3B` EXL3 `3.17 bpw` at `max_ctx = 1,048,576` on RTX 5070 Ti 16 GB):** `13.66 GiB` planned VRAM (`15.07 GiB` `nvidia-smi` with `871 MiB` free), **`3,916 tok/s`** prefill (`p711`), **`111–134 tok/s`** decode.
- **Full OpenAI Server Feature Parity (`apps/oai/`):**
  - Full HF-compatible Jinja2 engine (`oai_jinja.c`, 9 real HF templates = 95 byte-identical goldens + 105 exact HF token-ID parities) + trust-aware `velri_tokenize` anti-injection.
  - `/tokenize` and `/detokenize` endpoints.
  - Native `<think>...</think>` → `reasoning_content` / SSE `delta.reasoning_content`.
  - Native `<tool_call>...</tool_call>` → `tool_calls` / SSE `delta.tool_calls` + `finish_reason: "tool_calls"` (supporting both standard JSON and Qwen4 XML `<function=...><parameter=...>` formats, both special and literal tags).

---

## Upcoming Milestones

### Stage 13 — Additional Formats & Model Families (`GGUF`, `Qwen3.5`, `Gemma 4`, …)
- Add self-contained **GGUF** format plug-in (`src/formats/gguf/`) under the existing zero-edit plug-in contract (dense + K-quant / IQ quant kernels with pure-MatOp fallback).
- Expand declarative architectures (`src/models/arch/`) built strictly from shared `src/blocks/` and `src/models/layers/` (`Gemma 4`, `Qwen3.5`, DeepSeek/MLA variants), verified against official PyTorch references on CPU and Vulkan.

### Stage 14 — Multimodal Input (Image & Audio)
- Native C23 + GLSL 460 vision (`ViT` patch embedding + transformer blocks) and audio (`mel` + `Conformer`) encoders built on `velri-lib` MatOps, exposed through `include/velri/velri.h`, CLI, and `apps/oai/`.

### Stage 15 — Speculative Decoding (`MTP`)
- Multi-Token Prediction (`MTP`) speculative decoding reusing native `mtp.*` checkpoint weights with single-pass batched verification and lossless KV/GDN/conv state rollback.

### Stage 16 — Full Hybrid Continuous Batching & 3-Tier Caching (`VRAM → RAM → Disk`)
- Extend `velri_batch_engine` continuous batching across hybrid recurrent-state (`GDN`/conv) and sparse-attention (`QSA`) models.
- Optional 3-tier KV & prefix cache (`vram → ram → disk`) with bounded async eviction/promotion.

### Stage 17 — Auto-Tuned CLI & UX
- Zero-config `velri run <model>` / `velri serve <model>` with automatic hardware probing (free VRAM, RAM, NVMe, CPU physical cores/ISA) and automatic placement tuning while preserving declarative JSON configs as explicit overrides.

### Later
- **Portability:** AArch64/RISC-V CI & hardware verification, Windows native builds, Android NDK GPU benchmarks.
- **Optional backends:** self-contained CUDA C++ (`velri-lib/src/backend/cuda/`) or Metal Lego bricks if needed.
