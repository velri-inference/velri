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
Plug-in weight formats (`src/formats/<name>/`, starting with `.vtq`), tokenizer (`src/tokenizer/`), real weight binding for GPT-2 and Llama/Qwen2 family adapters, UNIX CLI (`apps/cli`), and OpenAI-compatible HTTP/SSE server (`apps/oai`) with chat templates, client-disconnect cancellation, paged-KV continuous batching (`velri_batch_engine`), and **KV Prefix Reuse**: O(delta) session rewind (`velri_session_common_prefix` / `velri_session_rewind_to`), O(1) LRU paged-KV prefix block cache with cross-request zero-copy deduplication, and `prompt_tokens_details.cached_tokens` reporting.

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

### Stage 10 *(Completed, December 2026)* — Performance at ≥ 90% of the Hardware Ceiling & Zero-Scratch Quantization
- **Honest ceiling calibration (`bench_vulkan`, `bench_cpu`, `bench_session --roofline`):** hardware ceilings are measured prior to plan execution (STREAM Read/Copy, FP32/FP64 FMA, BF16 VNNI, INT8 VNNI, CoopMat F16/BF16/INT8 with physical-core CPU pinning and race-free sink writes); `bench_session --roofline` reports measured ceilings, effective GB/s & TFLOPS, `%` of ceiling, and scratch arena bytes while keeping default CSV output 100% backward compatible. Added `--f16-matmul` for F16/BF16 CoopMat prefill sessions.
- **Zero-scratch tile-level VTQ dequantization (`src/formats/vtq/`):** deleted the 2-stage `vtq_trellis_dequant_f16` path (up to 32 MiB VRAM scratch); replaced it with single-stage `vtq_trellis_prefill_coopmat_f16` (`BM=256, BN=64, BK=64`, `31.1 KiB` SMEM, **`0 B` VRAM scratch** — **2.33×** faster at `T=64`, **1.96×** at `T=128`, **1.12×** at `T=512` on RTX 5070 Ti) and a single-source pure-C23 multi-ISA kernel `vtq_trellis_cpu.c` (`base`/`avx2`/`avx512`, zero `<immintrin.h>`, **2.3×–3.9×** on `base`, **1.14×–1.57×** on `avx2`, **1.31×–1.68×** on `avx512` up to **2.99 TFLOPS**). Verified by non-vacuous `test_vtq_quant` provider tests (`scratch_bytes == 0`, `num_stages == 1`, `base`/`avx2`/`avx512`, `T=15/73/145`).
- **Vulkan optimizations (RTX 5070 Ti):**
  - Replaced spilling `vk_gemm_f32_128x256` with double-buffered XOR-swizzled `vk_gemm_f32_128` (`BK=16`, `32 KiB` SMEM, **1.49×–1.91×** F32 GEMM speedup, `24.8–25.1 TFLOPS`); added strict-F32 unpacking `vk_gemm_f32x_{f16w,bf16w}_f32` (**14.6×** speedup on strict-F32 F16/BF16 prefill); enabled `Split-K` on CoopMat F16/BF16 (**+41%–43%** at `T=128`) and `256T` `w8a8_64_k128` (**+38%** at `T=128`).
  - Fused `LAYERNORM + LINEAR [+ GELU_TANH]` into `PIPE_LN_GEMV_F32` (`8 KiB` SMEM, bit-exact 0 ULP, eliminating 145 dispatches/barriers per GPT-2-XL decode token).
- **CPU optimizations (Ryzen 9 9950X, 16 threads):**
  - Added runtime-dispatched **AVX-512 BF16 (`vdpbf16ps`) GEMM** inside the single-source multi-ISA `velri-lib/src/backend/cpu/kernels/linear.c` (**0** stack spills, **2.0×–2.2×** speedup on `BF16->F32` up to **8.64 TFLOPS**).
  - Portable C23 8×8 vectorized `pack_b`, `VELRI_MC=516` + next-slab L2 prefetch, CCD home-task bitmap in `velri_pool`, exact 2D `(panel, row)` work balancer, and universal `VELRI_REGION_MULTI_LINEAR` across all dense linear modes (**+7.8%–15.4%** F32 GEMM, **+8.8%–8.9%** GPT-2-XL prefill).

**Verified (RTX 5070 Ti + Ryzen 9 9950X 16t):**
- **Vulkan decode:** GPT-2-XL 1.5B F32 **90.4%–90.7%** STREAM (`8.74–8.77 ms/tok`, `114 tok/s`, bit-exact hash `ccbff7eb63b6dc95`); Large `F32` **95.8%–99.6%**, `F16` **94.5%–97.3%**, `BF16` **94.0%–97.4%**, `W8A8` **87.0%–91.7%** (`951–977 tok/s`). **Vulkan prefill:** `F32` `p128`/`p512` **92.3% / 115.8%** PeakGEMM (`22.4 / 28.1 TFLOPS`), strict `F16`/`BF16` `p128` **91.4% / 94.8%**, `--f16-matmul` `p512` **93.6% / 91.1%** (`75.0 / 72.5 TFLOPS`; `bench_vulkan` `512×14336×4096`: **86.8 / 86.4 TFLOPS = 90.5% / 90.3% silicon**), `W8A8` `p512` **158.7 TFLOPS** (`110.6k tok/s`).
- **CPU decode (16t):** GPT-2-XL 1.5B F32 **93.2%–99.1%** STREAM (`66.1–66.5 GB/s`, `94.4–99.1 ms/tok`, exact hashes); Large `F32` **99.5%–101.5%**, `F16` **97.5%–102.7%**, `BF16` **94.1%–101.2%**, `W8A8` **90.9%–100.2%** (`78–90 tok/s`). **CPU prefill (16t):** GPT-2-XL `p512` **92.4%** PeakGEMM (`3.65 TFLOPS`), Large `p512` `F32`/`F16`/`BF16` **102.5% / 107.2% / 104.7%** (`4.40 / 4.71 / 4.63 TFLOPS`), `W8A8` `p512` **12.76 TFLOPS**.
- **Quality gates:** 4 independent reviews (final `PASS`), `check_architecture.py` (0 violations) + `test_check_architecture.py` (`23/23` OK), Clang 21 Release `-Werror` (`22/22` `ctest`), Lego matrix (`""`/`"cpu"`/`"vulkan"`/`"cpu;vulkan"`), GCC 15 Debug ASan/UBSan `-Werror` (`22/22` `ctest`, 0 errors, 0 warnings).

---

### Stage 11 *(Completed, December 2026)* — Qwen4, 20 Pure MatOps, `store: "disk"` & 4-Level Modular Layers
- **20 pure MatOps + `VELRI_OP_CUSTOM`:** added `CONV1D`, `DELTA_RULE`, `TOPK`, `INDEXED_LINEAR`, `AXIS_OP`, grouped `RMSNORM`, sparse `SDPA`/`MASK`, `SIGMOID`/`SOFTPLUS`/`SIGNED_SQRT`/`EXP` across CPU (multi-ISA C23), Vulkan (GLSL 460), and `minimal_matops` conformance.
- **Zero-copy NVMe `store: "disk"`:** 64-bit `pread` streaming (`src/formats/vtq/vtq_disk.c`) for multi-gigabyte tables (`ple/table` 20 GiB, `input-layer`) with `0 B` RAM/VRAM allocation and `0 B` hot-path allocs.
- **VTQ v2 packed routed MoE (`vtq.moe_trellis_16x256`) & sibling `tiktoken.model` auto-loading.**
- **4-level model architecture:** pure MatOps → reusable `src/blocks/` (`hyper_conn`, `gdn`, `ple`, `mlp`, `attention`/QSA) → reusable `src/models/layers/` (`gdn_layer.c`, `qsa_layer.c`) → 113-line declarative `src/models/arch/qwen4.c` supporting both `qwen4_moe` (`Qwen4-35B-A3B`) and dense `qwen4` (`Qwen4-27B`).

**Verified:** PyTorch parity `<= 7e-7` vs official `modeling_qwen4_moe.py` (CPU & Vulkan), `disk` vs `ram:0` = `0.00`, live `Qwen4-35B-A3B-VTQ` (`3.50 bpw`, `36 GiB`) on RTX 5070 Ti + 9950X including 2,248-token Needle-in-a-Haystack (`> indexer_budget=2048`), `check_architecture.py` (0 violations), Clang Release (`23/23`), Lego matrix, GCC Debug ASan/UBSan/LSan (`23/23`, 0 leaks).

---

### Stage 12 *(Completed, December 2026)* — Qwen4 & VTQ MoE Roofline Optimization
- **Hardware profiler & VTQ/GDN benchmark (`profile_session`, `tools/profile/summarize.py`, `tools/bench_vtq.c`):** per-op Vulkan GPU timestamps + CPU timings with honest STREAM/GEMM/CoopMat ceiling calibration and standalone dense/MoE VTQ + `DELTA_RULE` benchmarks.
- **Unified VTQ v2 dequantization across all 22 format codes (`src/formats/vtq/`):**
  - **Vulkan:** unified `uvec4` bit-parallel SWAR Galois decode (`linear_sg32_f32` + `moe_decode_sg32_f32`) and `CoopMat F16` prefill (`0 B` dequant scratch) across all `nl=16` formats (`k=2..6`, `VTQ_150..600`, including `VTQ_300` which makes up `88.5%` of live Qwen4 MoE), hoisted MoE rotation, and grouped-expert `CoopMat F16` MoE prefill (`0 B` dequant scratch).
  - **CPU:** multi-ISA pure-C23 (`base`/`avx2`/`avx512`, zero `<immintrin.h>`) 4-row `vpshufb` LUT decode covering `VTQ_300`, `VTQ_350`, `VTQ_450`, and `VTQ_150`.
- **Full Vulkan launch-graph capture & GDN/BF16 kernels (`velri-lib/src/backend/vulkan/`):** captured `SLICE_WRITE`, `BMM_SEQ_NT`, `TOPK`, `vtq.moe_*`, and `DELTA_RULE` inside the launch graph; spill-free `DELTA_RULE` decode (`85.3%` STREAM) & chunkwise WY prefill (`544.9k tok/s`); Split-K `F32xBF16W` GEMV.
- **Sequential `O_DIRECT` `.vtq_moe.data` streaming + async metadata prefetch (`src/formats/vtq/`, `src/runtime/program.c`, `src/platform/`):** container-offset-sorted `O_DIRECT` streaming directly into Vulkan/host weight buffers with `0 B` RAM staging buffers + batched `MADV_WILLNEED` prefetch for scattered per-expert `.vtq.slices`/`.vtq_moe.meta`.

- **Canonical model-agnostic semantic regions & split decode/prefill plans (`velri-lib/src/graph/regions.c`, `velri-lib/src/backend/vulkan/`, `src/runtime/{program,session}.c`):** added 5 canonical regions (`STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM`) + strided 3D `GATED_ACT` (zero new `velri_op_kind`, zero new `.comp` files), Wave32 register `TOPK`, 2-pass register-butterfly `ORTHO_DCT_FWHT`, `vec4` `ATTENTION_SPARSE`, and automatic shared-weight/shared-state split `max_t=1` decode + `max_t=chunk` prefill plans (`2,431 → 1,381` decode ops).
- **Leaner GPU VTQ kernels (`src/formats/vtq/`):** unified `vtq_unpack_u16_swar` for dense, low-SMEM (`4.6 KiB`, 6 WGs/SM) `16×256` `lane = 2*g + hc` super-tile `int8_t s_joint[4096]` Zero-Galois-ALU MoE decode + adaptive `4` bands/WG `moe_down` (`lm_head` `370.7 GB/s`, `prefill_qkv` `39.9 TF`, `prefill_out` `23.0 TF`, `moe_gu_vtq300` `232.7 GB/s` / `12.3 TF`, `moe_dn_vtq300` `163.9 GB/s` / `10.3 TF`).

**Verified (RTX 5070 Ti + Ryzen 9 9950X 15t):**
- **Live `Qwen4-35B-A3B-VTQ` (`3.50 bpw`, `ple/embed: disk`):**
  - **`40/40` Full GPU (`14.23 GiB` total VRAM, `0` CPU transfers):** decode **`75.07 tok/s`** (`13.32 ms/tok`, peak **`75.60 tok/s`** — **7.15×** vs Stage 11's `10.5 tok/s`), prefill (`p512`) **`1,655.89 tok/s`** (`309.20 ms`, `9.42 TFLOPS` — **62.1×** vs Stage 11's `26.7 tok/s`).
  - **`37/40` Hybrid GPU+CPU:** decode **`64.76 tok/s`** (`15.44 ms/tok`, peak `65.09 tok/s`), prefill (`p512`) **`1,063.73 tok/s`** (`481.33 ms`), cold load **`6.95 s`** (`2.24 GB/s`, `1.61 GiB` peak RSS — **4.8×** vs Stage 11's `33.3 s`), bit-exact trajectory hashes (`28347b9c671df950`, `ad3ff3c29548282d`).
- **`bench_vtq`:** Vulkan dense `qkv` `272.0 GB/s` / `39.90 TFLOPS`, `out` `222.0 GB/s` / `22.98 TFLOPS`, `lm_head` `370.7 GB/s`, MoE `VTQ_300` `gate_up` decode `0.0288 ms` (`232.7 GB/s`) / prefill `1.396 ms` (`12.31 TFLOPS`), `down` decode `0.0206 ms` (`163.9 GB/s`) / prefill `0.836 ms` (`10.28 TFLOPS`), `DELTA_RULE` decode `0.0063 ms` (`675.5 GB/s`, **85.3% STREAM**) / prefill `0.940 ms` (**544.9k tok/s**); CPU 15t dense up to `42.56 GB/s` / `2.75 TFLOPS`, MoE `VTQ_300` `gate_up` decode `0.167 ms` (`40.11 GB/s`, `60.0%` STREAM, `diff = 0.00`), `DELTA_RULE` prefill `2.07 ms` (`247.4k tok/s`).
- **Quality gates:** all 22 VTQ format codes CPU-vs-GPU parity (`test_vtq_quant`), `check_architecture.py` (0 violations) + `test_check_architecture.py`, Clang 21 Release `-Werror` (`23/23` `ctest`), Lego matrix (`""`/`"cpu"`/`"vulkan"`/`"cpu;vulkan"`), GCC 15 Debug ASan/UBSan/LSan `-Werror` (`23/23` `ctest`, 0 errors, 0 leaks).

---

### Stage 13 — Next Model Families (`Qwen3.5`, `Gemma 4`, …)
Expand declarative architecture blueprints (`src/models/arch/`) built strictly from shared `src/blocks/` and `src/models/layers/` (zero family-name branches in shared blocks): **`Qwen3.5`**, **`Gemma 4`**, and related hybrid/MoE/sliding-window families, verified against official PyTorch references on CPU and Vulkan.

---

### Stage 14 — Multimodal Input (Image & Audio)
Native C23 + GLSL 460 multimodal encoders built on `velri-lib` MatOps:
- **Image / Vision:** `ViT` patch embedding (3D/5D conv weights already supported via `VELRI_FORMAT_MAX_RANK = 8`), vision transformer blocks, and multimodal projectors into the decoder embedding stream.
- **Audio:** mel-spectrogram frontend and `Conformer` / audio encoder pipeline.
- End-to-end multimodal inputs through the public C API (`include/velri/velri.h`), CLI, and OpenAI-compatible server (`apps/oai/`).

---

### Stage 15 — Speculative Decoding (`MTP`)
Multi-Token Prediction (`MTP`) speculative decoding reusing the native `mtp.*` checkpoint weights (e.g. Qwen4 MTP heads): lightweight draft steps, single-pass batched verification, exact lossless greedy/sampling acceptance, and KV/recurrent-state (`GDN`/conv) rollback on rejected draft tokens.

---

### Stage 16 — Full Continuous Request Batching & Optional 3-Tier Caching (`VRAM → RAM → Disk`)
- **Full multi-request batching:** extend `velri_batch_engine` and `apps/oai/` continuous batching across all hybrid, MoE, sparse-attention (`QSA`), and recurrent-state (`GDN`/conv) architectures with adaptive backpressure queue policies and concurrent multi-slot decode/prefill scheduling.
- **Optional 3-tier KV & prefix cache (`vram → ram → disk`):** configurable hierarchical cache with async eviction/promotion across VRAM, host RAM, and NVMe disk for long-context prefix reuse across requests and server restarts, maintaining strict memory budgets and zero hot-path allocations.

---

### Stage 17 — Ollama-Style Auto-Tuned CLI & UX
Ergonomic zero-config user experience (`velri run <model>`, `velri serve <model>`):
- Automatic hardware probing (free VRAM, host RAM, NVMe bandwidth, CPU physical cores/ISA) and automatic placement & parameter selection (`store`/`compute`/`kv-cache`/`ple/table: disk`/`prefill-chunk-size`/`threads`/layer split) so models run near hardware ceilings out of the box without hand-writing JSON configs.
- Full declarative JSON config remains supported as an explicit override for power users and reproducible deployments.

---

### Later (unordered)
- **Portability:** AArch64/RISC-V builds and QEMU tests, Windows (Clang + native worker pool), Android NDK, guard-page contract tests for CPU kernels.
- **Vulkan breadth:** measurements across GPU vendors and Android; clean Vulkan validation and synchronization layers.
- **Future backends:** optional self-contained CUDA C++ (`velri-lib/src/backend/cuda/`) or Metal Lego bricks if needed.
