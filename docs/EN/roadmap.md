# Roadmap

[Русский](../RU/roadmap.md)

The goal is a verifiable, maintainable, fast native C23 engine (with zero Python or PyTorch at runtime) built on `velri-lib`, a library of composable MatOp kernels with **CPU + Vulkan** as the first backends. Every new or migrated piece is accepted only after checking correctness, memory cost, and full execution time.

**Kernel languages.** Kernels are written in **C23 (CPU)** and **GLSL 460 → SPIR-V 1.6 (Vulkan)** (migrated from Khronos Slang in December 2026 across Stages 7–9). A future CUDA backend, if needed, would use CUDA C++.

**Lego bricks are a hard requirement:** a new backend is one directory `velri-lib/src/backend/<name>/`, a new weight format is one directory `src/formats/<name>/`, with zero edits elsewhere.

Stages express dependencies. Every non-trivial stage starts with a one-page design approved by the project owner.

---

### Stage 0 *(Completed, archived on `archive/c23-cpu-legacy`)* — Initial C23/SIMD Baseline
This stage built the initial handwritten C23/SIMD CPU suite (`VelriLib::cpu` and legacy `cpu_linear`), the persistent `velri_pool` (pthreads), independent FP64/INT64 references, and root `Velri` integration (subdirectory and installed `VelriLib` CMake package). The handwritten SIMD suite served as the accuracy and throughput bar for Slang CPU and is preserved on branch `archive/c23-cpu-legacy`.

---

### Stage 1 *(Completed)* — Minimal `velri-lib` Core and Backend Contract
Implemented the `VelriLib::velri` library core ([velri-lib/docs/EN/architecture.md](../../velri-lib/docs/EN/architecture.md)):
- `Storage` / `TensorView`, explicit K/V roles (`VELRI_KV_SEPARATE` / `SHARED` / `DERIVED`), central operation registry, graph builder, and liveness-based scratch arena memory planner with UMA-aware reporting;
- 6-group C backend contract (`query_operation`, `prepare_op`, `submit`, `poll`, `wait`), static registration, and automatic `Device A → RAM staging → Device B` transfers;
- modular backend bricks (`-DVELRI_BACKENDS="cpu;vulkan"`, verified down to `""`), plus controllable `mock_async` backend (`tests/core/test_core_contract.c`).

---

### Stage 2 *(Completed)* — Slang MatOps AOT (CPU + Vulkan)
`slangc` is integrated into CMake as a build-time AOT compiler ([velri-lib/docs/EN/kernels.md](../../velri-lib/docs/EN/kernels.md)): shared Slang modules for the core MatOps (`GEMV`/`GEMM` in `F64`/`FP32`/`FP16`/`BF16`/`W8A8`/`W8A32`, norms, `RoPE`, activations, `Softmax`, `FWHT`, `QuantRow`, conversions), compiled to SPIR-V 1.6 and CPU `.o` (`base`/`avx2`/`avx512`), dispatched over `velri_pool` with `0 B` hot-path allocation and verified against independent C23 references. Stages 7–9 replace this toolchain.

---

### Stage 3 *(Completed)* — End-to-End Decoder & Engine Skeleton (CPU + Vulkan + Hybrid)
Streaming C23 JSON & cascading placement (`src/json/json.c`, `src/config/`), declarative architectures (`src/models/arch/`), DAG barrier elision, persistent Vulkan decode graph capture, FlashDecoding Split-KV, and the public C23 runtime (`include/velri/velri.h`: `Context`, `Model`, single/dual-plan zero-duplication `Program`, `Session`, zero-alloc sampler).

**Verified:** `prefill` and `decode` match independent fixtures across chunked/single-token splits on CPU, Vulkan, and hybrid `prefill-compute != compute` dual-plan placements with 0 weight/KV duplication, `0 B` hot-path allocations, multi-session isolation, and safe cancellation/reset.

---

### Stage 4 *(Completed)* — Real Models and Applications
Plug-in weight formats (`src/formats/<name>/`, starting with `.vtq`), typed-source BPE tokenizer (`src/tokenizer/`), real weight binding for GPT-2 and Llama/Qwen2 family adapters, UNIX CLI (`apps/cli`) and OpenAI-compatible HTTP server with chat templates (`apps/oai`).

---

### Stage 5 *(Completed, December 2026)* — Audit and Clean Contracts
- **Audit:** 74 findings fixed and independently reviewed.
- **Universal attention:** scalar flash attention for any subgroup size (16/32/64) and multi-token prefill; vendor-only NV FA2 path removed; generic `attention_prefill` kept as fallback where it measured faster.
- **Format plug-in contract:** auto-discovered formats, canonical HuggingFace tensor names, typed tokenizer source, and a pure-MatOp fallback for every `VELRI_OP_CUSTOM`, so any backend runs any format (proven by a toy test format).
- **`velri-lib` / engine split:** `velri-lib` keeps only graph IR, MatOps, typed graph builder (`velri_lib/builder.h`), canonical region emitters (`velri_region_sdpa`), planner, executor, and backends; blocks, layers, named weight manifest, placement scopes, KV sizing, and format hooks live in the engine (`src/blocks/`). Enforced by `tools/check_architecture.py`.

---

### Stage 6 *(Completed, December 2026)* — Fusion via Semantic Regions and Backend Tiers
Replaced per-backend pattern matchers (including CPU `try_fuse_multi_w8a8` and order-dependent Vulkan `velri_vk_match_fast_w8a8_decode`) with hierarchical library region emitters (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`, backend contract v6 with `describe_region_weight_pack`, `packed_inputs_mask`, `dead_outputs_mask`). Backends declare `supported_regions_mask` across tiers **T0** (pure MatOps), **T1** (+ SDPA), and **T2** (+ regions).

**Verified:** one `test_conformance` suite against `minimal_matops` passes on every backend and tier; `check_architecture.py`, Lego build matrix (`""`/`cpu`/`vulkan`/`cpu;vulkan`), and GCC Debug + ASan/UBSan are clean; A/B benchmarks vs `main` show zero regression (Vulkan F32 +5.88%, W8A8 untied +0.28%, W8A8 tied +23.61%, GPT-2-XL +0.04%, CPU F32 +0.09%, CPU W8A8 +0.27%).

---

### Parallel Track *(Completed, December 2026)* — Tokenizer by Specification
Implemented a fully generic, model-agnostic C23 tokenization pipeline (`src/tokenizer/tok_{unicode,norm,pretok,fastpath,added,model_bpe,model_unigram,model_wp_wl,postproc,decoder}.c`, `src/tokenizer/formats/{hf,sentencepiece,tiktoken}.c`) backed by vendored pure-C **Oniguruma v6.9.10** (UTF-8-only pruned core, BSD-2-Clause) and **utf8proc v2.10.0** (MIT) under `third_party/`:
- All 4 models (`BPE`, Viterbi `Unigram`, `WordPiece`, `WordLevel`), all 13 generic normalizers (including SentencePiece `Precompiled` Double-Array Trie), all 11 pre-tokenizers, `added_tokens` with full flag semantics (`special`/`single_word`/`lstrip`/`rstrip`/`normalized`), post-processors (`TemplateProcessing`, `ByteLevel`), and all 10 decoders (`decode_chain`). Legacy HF shorthand types (`BertNormalizer`, `BertPreTokenizer`, `BertProcessing`, `RobertaProcessing`) are desugared solely at the `src/tokenizer/formats/hf.c` loader boundary into generic primitives, with zero model-name hardcodes in the runtime engine.
- Regular expressions are executed by Oniguruma; optional accelerators (`tok_fastpath.c`) trigger only on exact byte-for-byte regex matches and are cross-checked against Oniguruma.
- Unknown component types, unknown options, or duplicate `"type"` keys fail fast at load time; special-token roles come strictly from `post_processor`, `tokenizer_config.json`, and `generation_config.json`; added public `velri_tokenizer_encode_ex`.
- `tiktoken` and `SentencePiece` (pure-C `.model` protobuf wire parser) converters lower into the same generic pipeline (`src/tokenizer/formats/{tiktoken,sentencepiece}.c`); weight container format plugins (`src/formats/<name>/`) feed the tokenizer via its generic API (`velri_tokenizer_source` / HF JSON buffers) without coupling `src/tokenizer/` to `src/formats/`.

**Verified:** 3 independent reviews (final `PASS`), `check_architecture.py` (0 violations), `tokenizer_spec` (`160/160` PASS including real `spiece.model`/`tokenizer.model` parity vs `tokenizer.json`), differential fuzzer `tools/fuzz_tokenizer.py` against HF `tokenizers 0.23.3` across **40 tokenizers** (30 real HF + 10 synthetic covering every component type, **80,000–160,000 checks** including `fastpath ON vs OFF`) with **0 mismatches**, Clang 21 Release `-Werror` (`17/17` CPU `ctest`), and GCC 15 Debug ASan/UBSan/LSan (`17/17` `ctest` + 19,200 fuzz checks with `0` leaks and `0` errors).

---

### Stage 7 *(Completed, December 2026)* — Vulkan Kernels: Slang → GLSL
Migrated all 123 SPIR-V pipelines (114 Vulkan production pipelines in `velri-lib/src/backend/vulkan/kernels/*.comp`, 6 benchmark ceilings in `velri-lib/tools/vk_ceilings.comp`, and 3 VTQ plugin pipelines in `src/formats/vtq/kernels/vtq_trellis.comp`) to GLSL 460 (`glslc` / `glslangValidator` + `spirv-val --target-env vulkan1.3`) with a single-source C23/GLSL ABI header `vk_abi_types.h` (44 structs, binary `.spv` `PushConstant <= 128 B` and `VK_SPV_SMEM_BYTES_*` verification). Removed `slangc` completely from Vulkan and VTQ.

**Verified:** 8 independent reviews `PASS`, Clang Release `21/21`, GCC Debug ASan/UBSan `21/21`, zero-`slangc` builds across `""`/`cpu`/`cpu;vulkan`, `check_architecture.py` (0 violations), A/B vs Slang on RTX 5070 Ti: Synth Llama F32 `-0.33%` (`max_abs_diff = 0.0`, bit-exact!), GPT-2-XL 1.5B `-1.34%`, GEMV `+0.18..+0.84%`, CoopMat F16 `+3.78%`, W8A8 fast decode GQA-2/4 `+0.4..+1.0%`.

---

### Stage 8 *(Completed, December 2026)* — CPU Kernels: Slang → C
Migrated all 59 CPU kernels (10 `.slang` files, 3,108 lines) into 8 single-source C23 files (`velri-lib/src/backend/cpu/kernels/{norm,rope,elementwise,batch_fusion,gather_copy,linear,batched_linear,flash_sdpa}.c` + `common.h`/`linear_shared.h`/`kernel_table.h`) compiled per ISA (`base`/`avx2`/`avx512` + AArch64) via `__attribute__((vector_size(...)))` and `_Float16` with zero `<immintrin.h>` (existing VNNI `w8a8.c` excepted). Promoted shared C/GLSL constants to `velri-lib/src/math/math_constants.h` and removed `slangc` completely from the CPU brick.

**Verified:** `velri_kernels` across `base`/`avx2`/`avx512`, `backend_conformance`, `-DVELRI_BACKENDS="cpu"` build with no `slangc`, Clang Release `21/21`, GCC Debug ASan/UBSan `16/16`, `check_architecture.py` (0 violations), 4 independent reviews `PASS`, A/B `bench_session cpu` vs `main` within noise (`base` +0.05%, `avx2` +0.53%, `avx512` -0.37%, trajectory hash `f667503c13754aaf`).

---

### Stage 9 *(Completed, December 2026)* — Toolchain and Rules Cleanup
Removed all remaining Slang artifacts (`velri-lib/cmake/slang_common.cmake`, `velri-lib/src/math/slang/`, `.agents/skills/slang-aot/`) and `slangc` steps from CMake, toolchains, and GitHub Actions CI (`cpu.yml`, `kernels.yml`, adding `glslang-tools` for Vulkan/Android jobs). Renamed `bench_slang_cpu` → `bench_cpu`, switched Vulkan generated paths to `generated/vulkan`, updated `tools/check_architecture.py` and its unit tests (enforcing C23 + GLSL 460 shared-math purity, `.comp`/`.glsl` orphan/include tracking, and zero `.slang` files), and updated `AGENTS.md`, skills, and all EN/RU documentation.

**Verified:** independent review `PASS`, `check_architecture.py` (0 violations), `test_check_architecture.py` (22/22 PASS), zero `.slang` files in tree, full build with `PATH="/usr/bin:/bin"` (zero `slangc`): Clang 21 Release `-Werror` (`21/21` `ctest` + `bench_session`, `profile_session`, `bench_cpu`, `bench_vulkan`), Lego matrix (`""`/`"cpu"`/`"vulkan"`/`"cpu;vulkan"`), GCC 15 Debug ASan/UBSan `-Werror` (`21/21` `ctest`).

---

### Stage 10 — Performance at ≥ 90% of the Hardware Ceiling
The ceiling is measured, not quoted: decode against a memory-bandwidth roofline (bytes read per token / bandwidth from our own STREAM-style microbenchmark), prefill against a compute roofline (useful FLOPs / peak from a GEMM microbenchmark per dtype). A design page fixes which models, quantization formats, context lengths, and batch sizes count, and how `bench_session` reports the percentage. Then per-kernel profiling against the roofline and fixing the largest gaps.

Quantized weights are never expanded into a scratch copy: dequantization happens per tile inside the GEMM/GEMV kernel (in shared memory), with 0 B of extra scratch. This replaces today's VTQ prefill path, which dequantizes the whole weight into an F16 scratch buffer (up to 32 MB) on every prefill call.

**Acceptance:** ≥ 90% of the measured ceiling on the agreed model set for CPU and Vulkan, decode and prefill; no scratch allocation for quantized weights.

---

### Stage 11 — Advanced Architectures
MoE first (new atomic MatOps such as `TOPK`, expert-indexed linear, weighted combine; MoE block in the engine plus a region emitter in the library), then `GatedDeltaNet` (`SIGMOID`/`SOFTPLUS`/`EXP`, depthwise `CONV1D`, `CUMSUM`, triangular solve, GDN region, batch-engine state). Later: sparse attention (`QSA`), `Hyper-Connections`, `PLE`, low-bit quantization with `velri-quantize`.

**Acceptance:** each mechanism and full model match independent reference implementations; shared blocks remain free of family-name branches.

---

### Later (unordered)
- **Portability:** AArch64/RISC-V builds and QEMU tests, Windows (Clang + native worker pool), Android NDK, guard-page contract tests for CPU kernels.
- **Vulkan breadth:** measurements across GPU vendors and Android; clean Vulkan validation and synchronization layers.
- **Hybrid execution:** disk-backed tables (PLE), transfer p50/p99 latencies, peak-memory verification across `vram`/`ram`/`disk` placements.
- **Serving:** multi-request batching, prefix reuse, speculative decoding (`MTP`), multimodal encoders (`ViT`, `Conformer`), bounded queues with backpressure and cancellation on client disconnect.
