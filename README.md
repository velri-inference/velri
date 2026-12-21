# Velri — Native C23 LLM Inference Engine (CPU + Vulkan)

**[Website](https://velri-inference.github.io/)** · **[English Docs](docs/EN/README.md)** · **[Русский](docs/RU/README.md)** · **[Velri-lib](velri-lib/README.md)** · **License: [MITNC-1.0](LICENSE)**

**Velri** (`v0.2.0`) is a source-available, native neural-network and LLM inference engine for **Linux, Windows, and Android**, designed to run large dense, hybrid, and Mixture-of-Experts models whose weights exceed GPU VRAM through explicit memory planning, CPU+GPU offloading, and direct, unbuffered `store: "disk"` row streaming. Written in **C23** behind a public **C23 API**, Velri pairs portable multi-ISA **C23 CPU kernels** (x86-64 AVX2, AVX-512 / VNNI / BF16, ARM64, RISC-V 64) with ahead-of-time compiled **GLSL 460 → Vulkan 1.3 / SPIR-V 1.6** compute shaders — with **zero Python, PyTorch, CUDA, LLVM, or shader compiler dependencies at runtime**.

---

## Velri Ecosystem

| Component | Role | Key Technologies |
| :--- | :--- | :--- |
| **`velri_engine`** (`include/velri/`, `src/`) | Inference engine, reusable model blocks (`src/blocks/`), cascading JSON placement, tokenizer, format plugins, and C23 runtime (`Context`, `Model`, `Program`, `Session`, `BatchEngine`) | C23, `GPT-2` / `Llama` / `Qwen2-3` / `Gemma 2-3` / `Qwen4` (`GDN` + `QSA` + `MoE` + `HC` + `PLE`), EXL3 multi-shard safetensors plugin, `store: "disk"` NVMe streaming, default F16 KV cache & on-the-fly `1M+` ctx RoPE |
| **[`velri-lib`](velri-lib/)** (`VelriLib::velri`, `v0.7.0`) | Standalone C23 tensor, graph, planner & compute library (`<velri_lib/velri_lib.h>`) | 20 pure MatOps + `VELRI_OP_CUSTOM`, 15 semantic regions, 9 multi-ISA C23 CPU kernel TUs (`base`/`avx2`/`avx512` + `vdpbf16ps` BF16 + VNNI W8A8), **172** Vulkan 1.3 GLSL 460 → SPIR-V 1.6 shaders (`CoopMat`, FlashAttention-2, Split-KV, streaming `SPARSE_INDEX_TOPK`, captured command replay) |
| **`velri` & `velri_oai`** (`apps/`) | UNIX CLI (`velri serve`, `velri inspect`) and zero-dependency OpenAI-compatible HTTP/1.1 + SSE server | HF-compatible Jinja2 chat templates, trust-aware anti-injection `velri_tokenize`, `<think>` → `reasoning_content`, `<tool_call>` → `tool_calls` (JSON + Qwen4 XML), KV prefix caching, continuous paged-KV batching |

---

## Verified Benchmarks

### Live `Qwen4-35B-A3B` EXL3 (`3.17 bpw`) at **`1,048,576` (1M) Context** (`velri serve`, RTX 5070 Ti 16 GB)

Config: `max_ctx = 1,048,576`, `prefill-chunk-size = 512` (default), F16 KV cache + F16 QSA indexer keys (`store: "ram:0"`), `input-layer` & `ple.table` (`21.19 GiB`) streamed from NVMe (`store: "disk"`), on-the-fly `freq_mode` RoPE (`528 B`), streaming `O(1)` `VELRI_REGION_SPARSE_INDEX_TOPK`:

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Planned `vulkan:0` VRAM** | **`13.66 GiB`** | `weights = 13.52 GiB`, `state = 63.1 MiB`, `scratch = 64.1 MiB`, `io/ovh = 11.8 MiB` |
| **Live `nvidia-smi` VRAM** | **`15,432 / 16,303 MiB`** | `871 MiB` free headroom at `1M` context (zero PCIe weight swap) |
| **Prefill (`711` tok)** | **`3,916 tok/s`** | `TTFT = 181.6 ms` (`2,869 tok/s` at `262` tok; `971 tok/s` at `35` tok) |
| **Decode (RAM KV + Disk PLE/Embed)** | **`111–134 tok/s`** | With `<think>` → `reasoning_content` & `<tool_call>` → `tool_calls` active |

### Dense End-to-End Session Roofline (`bench_session --roofline`, RTX 5070 Ti & Ryzen 9 9950X)

Measured against live hardware ceilings calibrated before each run (`STREAM Read/Copy` for decode, per-dtype `GEMM` for prefill; `0 B` hot-path allocations, exact trajectory hashes verified):

| Workload | Backend / Hardware | Decode (`ms/tok`, `%STREAM`) | Prefill (`TFLOPS`, `%PeakGEMM`) |
| :--- | :--- | :---: | :---: |
| **GPT-2-XL 1.5B F32** (`p128–p512`) | **Vulkan 1.3** (RTX 5070 Ti) | **`8.74–9.21 ms`** (`114 tok/s`, **`90.4%–90.7%`**) | `15.2–19.1 TFLOPS` (`78.5%` at `p512`) |
| **GPT-2-XL 1.5B F32** (`p64–p512`) | **CPU 16t** (Ryzen 9 9950X) | **`94.4–99.1 ms`** (`66.1–66.5 GB/s`, **`93.2%–99.1%`**) | **`3.65 TFLOPS`** (**`92.4%`** at `p512`) |
| **Large Llama F32** (`ctx 64–2048`) | **Vulkan 1.3** / **CPU 16t** | **`95.8%–99.6%`** / **`99.5%–101.5%`** | **`28.1 TF`** (`115.8%`) / **`4.40 TF`** (`102.5%`) |
| **Large Llama F16** (`prefill-matmul-bits=16`) | **Vulkan 1.3** / **CPU 16t** | **`94.5%–97.3%`** / **`97.5%–102.7%`** | **`75.0 TF`** (**`93.6%`**) / **`4.71 TF`** (`107.2%`) |
| **Large Llama BF16** (`prefill-matmul-bits=16`) | **Vulkan 1.3** / **CPU 16t** | **`94.0%–97.4%`** / **`94.1%–101.2%`** | **`72.5 TF`** (**`91.1%`**) / **`4.63 TF`** (`104.7%`) |
| **Large Llama W8A8** (`ctx 64–2048`) | **Vulkan 1.3** / **CPU 16t** | **`87.0%–91.7%`** (`977 tok/s`) / **`90.9%–100.2%`** | **`158.7 TF`** (`110.6k tok/s`) / **`12.8 TF`** |

### Dense Kernel Roofline (`Velri-lib`, Ryzen 9 9950X 16c & RTX 5070 Ti)

Measured via `bench_cpu --workers 16` (`1024×4096×4096` GEMM and cold-DRAM GEMV) and `bench_vulkan` (`512×14336×4096` GEMM and `14336×4096` GEMV, `0 B` hot-path allocations):

| Precision / Mode | CPU `1024×4096²` GEMM | CPU Cold-DRAM GEMV | Vulkan `512×14336×4096` GEMM | Vulkan `14336×4096` GEMV |
| :--- | :---: | :---: | :---: | :---: |
| **FP32 (`F32`)** | **`4.36 TFLOPS`** | `66.7–71.2 GB/s` | **`25.14 TFLOPS`** | **`799.8 GB/s`** (`98.2%`) |
| **FP16 → FP32 (`F16`)** | **`4.26 TFLOPS`** | `66.7–71.2 GB/s` | **`86.78 TFLOPS`** (`90.5%` sil.) | **`793.1 GB/s`** (`97.4%`) |
| **BF16 → FP32 (`BF16`)** | **`8.64–8.78 TFLOPS`** (`vdpbf16ps`) | `66.7–71.2 GB/s` | **`86.35 TFLOPS`** (`90.3%` sil.) | **`794.8 GB/s`** (`97.6%`) |
| **F32 × BF16 (`F32xBF16`)** | **`4.49 TFLOPS`** (`80.5%` FMA) | `66.7–71.2 GB/s` | **`21.63 TFLOPS`** *(strict F32)* | — |
| **FP64 (`F64`)** | **`2.03 TFLOPS`** | `67.0 GB/s` | — | — |
| **INT8 W8A8 (packed)** | **`18.16 TOPS`** (`82.0%` VNNI) | `65.6 GB/s` | **`236.5 TOPS`** (`512×4096²`) | **`790.0 GB/s`** (`97.0%`) |

### End-to-End 64-Token Decode (`TinyLlama-1.1B-Chat-v1.0`, W8A8, `batch=1`)

Full methodology and SHA-256 artifacts in **[English](docs/performance/decode64/README.EN.md)** · **[Русский](docs/performance/decode64/README.md)**:

| Backend | Hardware | 64-Token Time | Decode Speed | W8A8 Projection Ceiling Share |
| :--- | :--- | :---: | :---: | :---: |
| **CPU (AVX2)** | AMD Ryzen 9 9950X (16 cores, DDR5-6000) | `1048.04 ms` | **`61.07 tok/s`** | `91.57%` of streaming DRAM ceiling |
| **CPU (AVX-512)** | AMD Ryzen 9 9950X (16 cores, DDR5-6000) | `1064.62 ms` | **`60.12 tok/s`** | `91.14%` of streaming DRAM ceiling |
| **Vulkan 1.3** | NVIDIA RTX 5070 Ti (GDDR7) | `113.64 ms` | **`563.16 tok/s`** | `76.69%` weighted (`95.84%` on `32000×2048`) |

---

## Reducing SSD contention during decode

`store: "disk"` uses direct, unbuffered reads. It bypasses the OS page cache, **not the SSD queue**. While a slot with streamed inputs runs, Velri-lib suppresses its own optional prefetch hints across all volumes. It cannot cancel requests already submitted or control other processes.

1. Compare **p50, p95 and p99 time per token** with the SSD idle and under competing I/O. Use the same input IDs, context and KV placement. Measure time waiting for rows separately from GPU time.
2. If available, put disk-backed tables on a **different physical drive** from bulk transfers. Separate partitions on one SSD still share the device. Otherwise, stagger large transfers or limit competing jobs.
3. On Linux, consider cgroup v2 `io.max` for background jobs. Where supported, evaluate `io.latency` or `io.cost` and compare `mq-deadline` with the current scheduler. Test one change at a time. Velri does not change host settings.

In our [NVMe contention test (RU)](docs/RU/qsa-decode-profile.md), eight competing readers raised median decode latency from 6.80 to 12.32 ms while Vulkan wait time stayed near 6.2 ms. Raising `ionice` priority alone did not reliably protect reads on that system.

---

## Current Capabilities

- **`VelriLib::velri` (`v0.7.0`) in [`velri-lib/`](velri-lib/):**
  - Modular Lego-brick architecture (`-DVELRI_BACKENDS="cpu;vulkan"`, verified down to `""` zero-backend builds by `tools/check_architecture.py` and `test_core_contract`): **20 pure MatOps** + sanctioned `VELRI_OP_CUSTOM`, **15 semantic region emitters** (including `VELRI_REGION_SDPA`, `VELRI_REGION_SPARSE_INDEX_TOPK`, `VELRI_REGION_STREAM_MIX`, `VELRI_REGION_RECURRENT_GATE`, `VELRI_REGION_CONV1D_ACT`, `VELRI_REGION_GATED_RMSNORM`), liveness scratch planner, UMA-aware memory report, plan-shared weights, `velri_ext_op_desc` plugin ABI, device-resident state with UVA/ReBAR zero-copy host-KV support, and concurrent isolated execution slots (`0 B` hot-path allocations).
  - **CPU backend (`src/backend/cpu/`):** 9 portable multi-ISA C23 kernel TUs (`base`/`avx2`/`avx512`, plus `vdpbf16ps` BF16 and VNNI W8A8), persistent physical-core-pinned `velri_pool`, streaming `SPARSE_INDEX_TOPK`, and on-the-fly `freq_mode` RoPE.
  - **Vulkan backend (`src/backend/vulkan/`):** **172** `spirv-val`-verified GLSL 460 → SPIR-V 1.6 compute pipelines (`69` single-source C23/GLSL `vk_abi_types.h` structs), `VK_KHR_cooperative_matrix`, FlashAttention-2, Split-KV decode, persistent captured decode command buffers, streaming `O(1)` `sparse_index_topk.comp` with adaptive Split-K, and FMA-free 12-bit exact on-the-fly RoPE supporting `1M+` contexts across all Vulkan GPUs (including `llvmpipe`).
- **Velri Engine (`velri_engine`, `v0.2.0`):**
  - Public C23 runtime ([`include/velri/velri.h`](include/velri/velri.h)): `Context`, `Model`, split decode/prefill `Program` (shared weights & state, live progress callbacks, `inspect`, default F16 KV cache, default `prefill-chunk-size = 512`, automatic `indexer.keys` → `kv-cache.store` inheritance, auto on-the-fly `freq_mode` RoPE), `Session`, `BatchEngine`, lock-free `Cancel`, and zero-alloc sampler.
  - **Plug-in weight formats (`src/formats/<name>/`):** auto-discovered one-directory format contract with built-in **EXL3** multi-shard `.safetensors` plugin (`src/formats/exl3/`: `2–8 bpw` trellis quantization with `H256` Hadamard rotation, **24** Vulkan CoopMat/decode shaders, multi-ISA C23 CPU kernels `base`/`avx2`/`avx512`/`avx512vnni`, packed routed MoE, fused gated projections, quantized ring `embed_tokens`, `store: "disk"` NVMe row streaming, and mandatory pure-MatOp fallback via `materialize_weight`).
  - **Model architectures (`src/models/arch/`):** `GPT-2`, `Llama` (`Llama 2/3`, `Mistral`, `Qwen2/2.5/3`), `Gemma` (`Gemma 2/3`), and `Qwen4` (`qwen4` dense & `qwen4_moe` combining `GatedDeltaNet`, `Qwen Sparse Attention`, `MoE`, `Hyper-Connections`, and disk-streamed `PLE`).
  - **Spec-compliant pure-C23 tokenizer (`src/tokenizer/`):** `BPE`, Viterbi `Unigram`, `WordPiece`, `WordLevel`, SentencePiece `.model`, `tiktoken`, and HuggingFace `tokenizer.json` via vendored pure-C Oniguruma + utf8proc (`0` mismatches vs HF `tokenizers` across 40 tokenizers), with trust-span `velri_tokenize` preventing special-token injection.
- **Standalone Applications (`apps/`):**
  - **`apps/oai/` (`velri_oai`):** zero-dependency OpenAI-compatible HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`), full HF-compatible Jinja2 chat template engine (`9` real HF templates verified byte-identically against Python `jinja2`), `<think>...</think>` → `reasoning_content`, `<tool_call>...</tool_call>` → `tool_calls` (both JSON and Qwen4 XML formats, sync + SSE, `finish_reason: "tool_calls"`), KV prefix reuse (`prompt_tokens_details.cached_tokens`), paged-KV continuous batching, and client-disconnect cancellation.
  - **`apps/cli/` (`velri`):** UNIX-style CLI with `velri serve` and `velri inspect` (`stdout`/`stderr` separation, `-c -` stdin config, live weight-load progress bar, load timings, hardware dashboard, `inspect --json`, and per-request Prefill/Decode logs).

---

## Quick Build & Test

Requires CMake 3.21+, Ninja, Clang 18+ or GCC 14+ (C23 mode), and — when `"vulkan"` is enabled in `VELRI_BACKENDS` — Vulkan Headers plus `glslc` (shaderc) or `glslangValidator` (`glslang-tools`) and optional `spirv-val` (`spirv-tools`):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DVELRI_BACKENDS="cpu;vulkan"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`glslc` / `glslangValidator` are build-time AOT tools only (zero shader-compiler or LLVM runtime dependency). Omit `vulkan` (`-DVELRI_BACKENDS="cpu"`) for a pure C23 CPU build with zero Vulkan SDK or shader-compiler dependencies, or pass `-DVELRI_BUILD_BENCHMARKS=ON` to build `bench_session`, `bench_exl3`, `bench_cpu`, and `bench_vulkan`. For standalone library builds, cross-compilation (Android, Windows, ARM64, RISC-V 64), and package installation, see [velri-lib/README.md](velri-lib/README.md).

Run the UNIX CLI and OpenAI-compatible server directly after building:

```sh
./build/velri inspect                          # list devices (or --json)
./build/velri inspect -c config.json --json    # inspect placement & memory plan (dry-run)
./build/velri serve -c config.json             # start OpenAI HTTP/SSE server
```

---

## Design Principles

- **Portable kernels without runtime compilers:** `velri-lib` shares cross-language math constants (`velri-lib/src/math/math_constants.h`) across multi-ISA C23 CPU kernels (`base`/`avx2`/`avx512`, BF16 `vdpbf16ps`, VNNI W8A8) and AOT-compiled GLSL 460 → SPIR-V 1.6 Vulkan compute shaders (`vk_abi_types.h` single-source C23/GLSL ABI) — zero compiler at runtime.
- **Strict Lego-brick modularity:** adding a compute backend is one self-contained directory `velri-lib/src/backend/<name>/`; adding a weight format is one self-contained directory `src/formats/<name>/` (verified automatically by `tools/check_architecture.py` and zero-backend CI builds).
- **Blocks without family branches:** assemble models from reusable backend-agnostic blocks (`src/blocks/`) and pure MatOps + semantic regions; adding a model never hardcodes family names into shared kernels or backends.
- **Values are not allocations:** `K` and `V` are input roles that may share storage or derive from other state; allocators reserve only declared storage.
- **Prepare once, zero heap allocations per step:** pack weights, select AOT kernels, build pipelines, and allocate slots during `prepare` (`0 B` hot-path allocations during `velri_session_step`).
- **Verify honestly:** every kernel and region has an independent C23 reference (`test_kernels`, `backend_conformance`), memory bounds checks (`guard pages` + ASan/UBSan), and full-call benchmarks compared against measured physical hardware ceilings.

---

## Reviewing Velri-lib kernels against GGML

Use [GGML source](https://github.com/ggml-org/llama.cpp/tree/c3df4b7e22a1ac38da663552d19e649dd97ca936/ggml/src) as an independent comparison point to find correctness bugs, missed fast paths and unnecessary work in Velri-lib. GGML is not a runtime dependency or the correctness oracle.

- **Trace actual dispatch.** Record both revisions. Match operation semantics, shapes, strides, precision and hardware features before comparing CPU SIMD loops or Vulkan shaders. Check fallback conditions, memory access, synchronization and fusion boundaries.
- **Reproduce discrepancies.** Add a small regression case against Velri-lib’s independent reference. Include boundary sizes, tails and ties where applicable. Preserve numerical tolerances, deterministic behavior and zero hot-path allocations.
- **Measure before adopting.** Benchmark the original and candidate Velri-lib implementations on identical inputs and hardware. Report kernel or graph latency separately from end-to-end prefill and decode. Credit adapted code and retain its license notices.

The [source audit (RU)](docs/RU/ggml-kernel-audit.md) led to a radix-select adaptation that reduced QSA indexer graph time from 233 to 158 µs at 4,096 blocks on an RTX 5070 Ti. The alternative dense Split-KV policy was slower and was not adopted. These are **Velri-lib before/after results**, not a head-to-head benchmark against GGML.

---

## Documentation

English and Russian pages stay in 1:1 sync with reciprocal links on every page.

| English | Русский | Contents |
| :--- | :--- | :--- |
| [Reading Guide](docs/EN/README.md) | [Карта документации](docs/RU/README.md) | Overview and navigation |
| [Architecture & Stack](docs/EN/architecture.md) | [Архитектура и стек](docs/RU/architecture.md) | Engine pipeline, format plugins, build, and dependencies |
| [Blocks & Configuration](docs/EN/blocks-and-config.md) | [Блоки и конфигурация](docs/RU/blocks-and-config.md) | Model composition, KV/indexer defaults, and JSON placement schema |
| [Public C API & Server](docs/EN/api.md) | [Внешний C API и сервер](docs/RU/api.md) | `Context`, `Model`, `Program`, `Session`, `BatchEngine`, CLI, OpenAI HTTP/SSE API (`reasoning_content`, `tool_calls`) |
| [Performance Methodology](docs/EN/performance.md) | [Методика измерений](docs/RU/performance.md) | TFLOPS/TOPS, GB/s, ceilings, and tables |
| [TinyLlama Decode64 Report](docs/performance/decode64/README.EN.md) | [Отчёт Decode64](docs/performance/decode64/README.md) | 9950X CPU & RTX 5070 Ti Vulkan W8A8 decode results |
| [Roadmap](docs/EN/roadmap.md) | [План работ](docs/RU/roadmap.md) | Completed stages and upcoming milestones |
| [Glossary](docs/EN/glossary.md) | [Словарь](docs/RU/glossary.md) | Velri, `velri-lib`, kernel, and model terms |
| [Velri-lib Architecture](velri-lib/docs/EN/architecture.md) | [Архитектура Velri-lib](velri-lib/docs/RU/architecture.md) | Library boundary, graph, 20 MatOps, 15 regions, backend registry |
| [CPU & Vulkan Kernels](velri-lib/docs/EN/kernels.md) | [Кернелы CPU и Vulkan](velri-lib/docs/RU/kernels.md) | Multi-ISA C23 CPU & GLSL 460 SPIR-V 1.6 Vulkan |
| [Execution & Sync](velri-lib/docs/EN/execution.md) | [Исполнение и синхронизация](velri-lib/docs/RU/execution.md) | `prepare`, UMA budgets, hybrid CPU+Vulkan, UVA/ReBAR, cancellation |

---

## FAQ

- **What language is Velri written in?** Pure C23 behind a C23 public API, with multi-ISA C23 CPU kernels and ahead-of-time compiled GLSL 460 → SPIR-V 1.6 Vulkan compute shaders. Velri is **not** written in Rust and does **not** require CUDA.
- **Does Velri need a shader compiler, LLVM, or Python at runtime?** No. `glslc`/`glslangValidator` is a build-time tool only (and not needed at all for CPU-only builds); shipped binaries have zero runtime compiler, Python, or PyTorch dependencies.
- **What weight format does Velri load out of the box?** Multi-shard HuggingFace **EXL3** `.safetensors` checkpoints (`2–8 bpw` trellis quantization + dense F16/BF16/F32 tensors, sibling `config.json`, `tokenizer.json`/`tiktoken.model`, and `chat_template.jinja`) via the self-contained `src/formats/exl3/` plugin — with a clean plug-in contract (`src/formats/<name>/`) for adding further formats such as GGUF with zero edits elsewhere.
- **Can I use the compute library without the full engine?** Yes — [`velri-lib`](velri-lib/README.md) builds and installs standalone as `VelriLib::velri` (`find_package(VelriLib 0.7.0 EXACT CONFIG REQUIRED)`).

---

## License & Citation

The Vulkan sparse indexer adapts radix selection from [GGML](https://github.com/ggml-org/llama.cpp/blob/c3df4b7e22a1ac38da663552d19e649dd97ca936/ggml/src/ggml-vulkan/vulkan-shaders/topk_radix_select.comp) ([MIT](velri-lib/LICENSE.ggml)). Thanks to the GGML authors. Velri does not depend on GGML. See the [kernel comparison (RU)](docs/RU/ggml-kernel-audit.md).

Original work is available under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**. This is a source-available license, not OSI-approved open source. Third-party code retains its original licenses.

If you reference Velri in code, benchmarks, or papers, see [`CITATION.cff`](CITATION.cff).
