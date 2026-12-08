# Velri — Native C23 LLM Inference Engine (CPU + Vulkan)

**[Website](https://velri-inference.github.io/)** · **[English Docs](docs/EN/README.md)** · **[Русский](docs/RU/README.md)** · **[Velri-lib](https://github.com/velri-inference/velri-lib)** · **[VTQ Quantization](https://github.com/velri-inference/vtq-research)** · **[llms.txt](llms.txt)** · **License: [MIT](LICENSE)**

**Velri** is an open-source, native neural-network and LLM inference engine for **Linux, Windows, and Android**, designed to run large models whose weights exceed GPU VRAM through explicit memory planning and CPU+GPU offloading. Written in **C23** behind a public **C23 API**, Velri pairs portable multi-ISA **C23 CPU kernels** (x86-64 AVX2, AVX-512 / VNNI, ARM64, RISC-V 64) with ahead-of-time compiled **GLSL 460 → Vulkan 1.3 / SPIR-V 1.6** compute shaders — with **zero Python, PyTorch, CUDA, LLVM, or shader compiler dependencies at runtime**.

---

## Velri Ecosystem

| Repository | Role | Key Technologies |
| :--- | :--- | :--- |
| **[velri-inference/velri](https://github.com/velri-inference/velri)** *(this repo)* | Inference engine, model composition, placement planner, and C23 runtime (`Context`, `Model`, `Program`, `Session`) | C23, cascading JSON placement, GPT-2 / Llama / Qwen2 runtime |
| **[velri-inference/velri-lib](https://github.com/velri-inference/velri-lib)** *(also in [`velri-lib/`](velri-lib/))* | Standalone C23 computation library (`VelriLib::velri`) — tensor views, liveness scratch planner, graphs, and backends | 59 multi-ISA C23 CPU kernels (`base`/`avx2`/`avx512` + `vdpbf16ps` BF16 + VNNI W8A8), 117 Vulkan 1.3 GLSL 460 → SPIR-V 1.6 shaders (`CoopMat`, FlashAttention-2) |
| **[velri-inference/vtq-research](https://github.com/velri-inference/vtq-research)** | **VTQ** (*Velri Trellis Quant*, `.vtq` v2) hardware-co-designed `16×256` trellis weight quantization (`1.5–6.0 bpw`) | Tail-biting Ungerboeck TCQ, Outer-DCT rotation, multi-ISA C23 (`base`/`avx2`/`avx512`, up to `2.99 TFLOPS`) & 0-scratch Vulkan CoopMat F16 (`36/36` KLD wins vs EXL3 & GGUF) |

---

## Verified Benchmarks

### Stage 10 End-to-End Session Roofline (`bench_session --roofline`, RTX 5070 Ti & Ryzen 9 9950X)

Measured against live hardware ceilings calibrated before each run (`STREAM Read/Copy` for decode, per-dtype `GEMM` for prefill; `0 B` hot-path allocations, exact trajectory hashes verified):

| Workload | Backend / Hardware | Decode (`ms/tok`, `%STREAM`) | Prefill (`TFLOPS`, `%PeakGEMM`) |
| :--- | :--- | :---: | :---: |
| **GPT-2-XL 1.5B F32** (`p128–p512`) | **Vulkan 1.3** (RTX 5070 Ti) | **`8.74–9.21 ms`** (`114 tok/s`, **`90.4%–90.7%`**) | `15.2–19.1 TFLOPS` (`78.5%` at `p512`) |
| **GPT-2-XL 1.5B F32** (`p64–p512`) | **CPU 16t** (Ryzen 9 9950X) | **`94.4–99.1 ms`** (`66.1–66.5 GB/s`, **`93.2%–99.1%`**) | **`3.65 TFLOPS`** (**`92.4%`** at `p512`) |
| **Large Llama F32** (`ctx 64–2048`) | **Vulkan 1.3** / **CPU 16t** | **`95.8%–99.6%`** / **`99.5%–101.5%`** | **`28.1 TF`** (`115.8%`) / **`4.40 TF`** (`102.5%`) |
| **Large Llama F16** (`--f16-matmul` on VK) | **Vulkan 1.3** / **CPU 16t** | **`94.5%–97.3%`** / **`97.5%–102.7%`** | **`75.0 TF`** (**`93.6%`**) / **`4.71 TF`** (`107.2%`) |
| **Large Llama BF16** (`--f16-matmul` on VK) | **Vulkan 1.3** / **CPU 16t** | **`94.0%–97.4%`** / **`94.1%–101.2%`** | **`72.5 TF`** (**`91.1%`**) / **`4.63 TF`** (`104.7%`) |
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

Single request after a 128-token prompt, 64 dependent greedy decode steps through the public `velri_session_step` API (mean of 3 interleaved processes per backend; full methodology and SHA-256 artifacts in **[English](docs/performance/decode64/README.EN.md)** · **[Русский](docs/performance/decode64/README.md)**):

| Backend | Hardware | 64-Token Time | Decode Speed | W8A8 Projection Ceiling Share |
| :--- | :--- | :---: | :---: | :---: |
| **CPU (AVX2)** | AMD Ryzen 9 9950X (16 cores, DDR5-6000) | `1048.04 ms` | **`61.07 tok/s`** | `91.57%` of streaming DRAM ceiling |
| **CPU (AVX-512)** | AMD Ryzen 9 9950X (16 cores, DDR5-6000) | `1064.62 ms` | **`60.12 tok/s`** | `91.14%` of streaming DRAM ceiling |
| **Vulkan 1.3** | NVIDIA RTX 5070 Ti (GDDR7) | `113.64 ms` | **`563.16 tok/s`** | `76.69%` weighted (`95.84%` on `32000×2048`) |

---

## Current Status

- **`VelriLib::velri` (v0.7.0) is implemented and verified in [`velri-lib/`](velri-lib/):**
  - Modular Lego-brick architecture (`-DVELRI_BACKENDS="cpu;vulkan"`, verified down to zero-backend builds by `tools/check_architecture.py` and `test_core_contract`): pure MatOps (`ops/`) + sanctioned `VELRI_OP_CUSTOM`, graph builder and region emitters (`builder.h`, `velri_region_sdpa`), liveness scratch planner, UMA-aware memory report, plan-shared weights (`velri_plan_bind_weight_host` and `velri_plan_bind_weight_stream`), `velri_ext_op_desc` custom-op plugin ABI, device-resident state with explicit host sync, and independent concurrent execution slots.
  - Native multi-ISA C23 CPU kernels (portable base, x86-64 AVX2/AVX-512, ARM64, RISC-V 64) and AOT GLSL 460 → Vulkan 1.3 / SPIR-V 1.6 shaders (`glslc`/`glslangValidator` + `spirv-val` with `CoopMat`, FlashAttention-2, Split-K/Split-KV, and a 4×16 MiB write-combined async upload ring), verified by `test_kernels` ([Kernels](velri-lib/docs/EN/kernels.md)).
- **Velri Engine (`velri_engine`) is implemented and verified:**
  - Public C23 runtime ([`include/velri/velri.h`](include/velri/velri.h)): `Context`, `Model`, single- and dual-plan `Program` (with live prepare progress callbacks and `inspect`), `Session`, `BatchEngine`, lock-free `Cancel`, zero-alloc sampler, engine-internal reusable blocks & named placement builder (`src/blocks/`), and cascading JSON placement configs ([`examples/serve-dense.json`](examples/serve-dense.json); aspirational target schemas in [`examples/target-schema/`](examples/target-schema/)).
  - Self-contained `.vtq` v2 container reader (multi-shard dense F32/F16/BF16/W8A8 + `vtq.trellis_16x256` ExtOp plugin with single-source multi-ISA C23 CPU kernels [`base`/`avx2`/`avx512`, up to `2.99 TFLOPS`] and `0 B` VRAM scratch Vulkan CoopMat F16 tile-dequantization prefill), double-buffered `2×16 MiB` `O_DIRECT` disk-to-VRAM weight streaming with sequential offset sorting and page-cache eviction (`~5.6 GB/s` cold NVMe on GPT-2 XL F32), spec-compliant pure-C23 tokenizer (`BPE`, `Unigram`, `WordPiece`, `WordLevel`, SentencePiece `.model`, `tiktoken`, HF `tokenizer.json` via vendored Oniguruma + utf8proc; `0` mismatches vs HF `tokenizers` across 40 tokenizers), and GPT-2 / Llama / Qwen2 models.
- **Standalone Apps (`apps/`) are implemented and verified:**
  - **`apps/oai/` (`velri_oai`):** zero-dependency OpenAI-compatible HTTP/1.1 + SSE server library (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, CORS, UTF-8 safe streaming, stop sequences, O(delta) session & O(1) LRU paged-KV prefix reuse with `prompt_tokens_details.cached_tokens`, shared paged-KV continuous batching when `max-concurrent-requests > 1`, client-disconnect cancellation, and per-request Prefill/Decode timings).
  - **`apps/cli/` (`velri`):** UNIX-style CLI with `velri serve` and `velri inspect` (`stdout`/`stderr` separation, `-c -` stdin config, live weight-load progress bar, Model Load Graph, server/hardware dashboard, `inspect --json`, and per-request Prefill/Decode speed logs).
- **Stage 11 — Modern Complex Architectures & Disk Offloading (implemented & verified):**
  - Composable, model-agnostic building blocks (`src/blocks/`) and reusable hybrid layers (`src/models/layers/{gdn_layer,qsa_layer}.c`) over 20 pure MatOps + `VELRI_OP_CUSTOM`: **GatedDeltaNet (GDN)** linear-attention recurrence, **Mixture-of-Experts (MoE)** with packed VTQ routed experts (`vtq.moe_trellis_16x256`, `0 B` VRAM scratch) + shared expert, **Query-Sparse Attention (QSA)** indexer & sparse SDPA, **Hyper-Connections**, optional **Per-Layer N-gram Embeddings (PLE)**, and zero-copy **`store: "disk"`** NVMe row-streaming (`0 B` RAM/VRAM allocation for multi-gigabyte tables). Verified end-to-end on **Qwen4** (`qwen4_moe` / `qwen4`, 113-line [qwen4.c](src/models/arch/qwen4.c)), including live 35B-A3B inference on **[Vemloir/Qwen4-35B-A3B-VTQ](https://huggingface.co/Vemloir/Qwen4-35B-A3B-VTQ)** (roofline optimization pass next).
- The earlier handwritten C23/SIMD CPU backend and deprecated `VelriLib::cpu_linear` target are preserved for reference on branch `archive/c23-cpu-legacy`. Next architecture and serving milestones live in [Roadmap](docs/EN/roadmap.md).

---

## Quick Build & Test

Requires CMake 3.21+, Ninja, Clang 18+ or GCC 14+ (C23 mode), and — when `"vulkan"` is enabled in `VELRI_BACKENDS` — Vulkan Headers plus `glslc` (shaderc) or `glslangValidator` (`glslang-tools`) and optional `spirv-val` (`spirv-tools`):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DVELRI_BACKENDS="cpu;vulkan"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`glslc` / `glslangValidator` are build-time AOT tools only (zero shader-compiler or LLVM runtime dependency). Omit `vulkan` (`-DVELRI_BACKENDS="cpu"`) for a pure C23 CPU build with zero Vulkan SDK or shader-compiler dependencies, or pass `-DVELRI_BUILD_BENCHMARKS=ON` to build `bench_session`, `bench_cpu`, and `bench_vulkan`. For standalone library builds, cross-compilation (Android, Windows, ARM64, RISC-V 64), and package installation, see [velri-lib/README.md](velri-lib/README.md).

Run the UNIX CLI and OpenAI-compatible server directly after building:

```sh
./build/velri inspect                          # list devices (or --json)
./build/velri inspect -c config.json --json    # inspect placement & memory plan
./build/velri serve -c config.json             # start OpenAI HTTP/SSE server
```

With benchmarks enabled, `build/bench_session cpu 16 --roofline` or `build/bench_session vulkan --roofline` (add `--f16-matmul` for F16/BF16 CoopMat prefill) calibrates physical STREAM/GEMM ceilings and reports end-to-end prefill/decode `%` of ceiling, `GB/s`, `TFLOPS`, and scratch arena sizes. To benchmark a real checkpoint, convert a HuggingFace safetensors directory with `python3 tools/convert_to_vtq.py SNAPSHOT model.vtq --dtype w8a8` (NumPy required), then run `build/bench_session cpu 16 --roofline --weights model.vtq` or `build/bench_session vulkan --roofline --weights model.vtq`. See the [measurement protocol](tools/decode64-method.md) and the 9950X / RTX 5070 Ti results ([English](docs/performance/decode64/README.EN.md) · [Русский](docs/performance/decode64/README.md)).

---

## Design Principles

- **Portable kernels without runtime compilers:** `velri-lib` shares cross-language math constants (`velri-lib/src/math/math_constants.h`) across multi-ISA C23 CPU kernels (`base`/`avx2`/`avx512`, plus `vdpbf16ps` BF16 folded into `kernels/linear.c` and VNNI W8A8) and AOT-compiled GLSL 460 → SPIR-V 1.6 Vulkan compute shaders (`vk_abi_types.h` single-source C23/GLSL ABI) — zero compiler at runtime (while the engine's optional `vtq.trellis_16x256` format plugin pairs a single-source multi-ISA C23 CPU kernel [`base`/`avx2`/`avx512`] with `0 B` scratch GLSL 460 SPIR-V GPU kernels sharing `vtq_trellis_constants.h`).
- **Blocks without family branches:** assemble models from reusable blocks and operations; adding a model never hardcodes family names into shared kernels or backends.
- **Values are not allocations:** `K` and `V` are input roles that may share storage or derive from other state; allocators reserve only declared storage.
- **Prepare once, zero heap allocations per step:** pack weights, select AOT kernels, build pipelines, and allocate slots during `prepare`.
- **Verify honestly:** every kernel has an independent C23 reference, memory bounds checks (`guard pages` + ASan/UBSan), and full-call benchmarks compared against measured physical hardware ceilings.

---

## Documentation

English and Russian pages stay in 1:1 sync with reciprocal links on every page.

| English | Русский | Contents |
| :--- | :--- | :--- |
| [Reading Guide](docs/EN/README.md) | [Карта документации](docs/RU/README.md) | Overview and navigation |
| [Architecture & Stack](docs/EN/architecture.md) | [Архитектура и стек](docs/RU/architecture.md) | Engine pipeline, build, and dependencies |
| [Blocks & Configuration](docs/EN/blocks-and-config.md) | [Блоки и конфигурация](docs/RU/blocks-and-config.md) | Model composition and JSON placement schema |
| [Public C API](docs/EN/api.md) | [Внешний C API](docs/RU/api.md) | `Context`, `Model`, `Program`, `Session`, OpenAI-compatible HTTP/SSE API |
| [Performance Methodology](docs/EN/performance.md) | [Методика измерений](docs/RU/performance.md) | TFLOPS/TOPS, GB/s, ceilings, and tables |
| [TinyLlama Decode64 Report](docs/performance/decode64/README.EN.md) | [Отчёт Decode64](docs/performance/decode64/README.md) | 9950X CPU & RTX 5070 Ti Vulkan W8A8 decode results |
| [Roadmap](docs/EN/roadmap.md) | [План работ](docs/RU/roadmap.md) | Stages and acceptance criteria |
| [Glossary](docs/EN/glossary.md) | [Словарь](docs/RU/glossary.md) | Velri, `velri-lib`, kernel, and model terms |
| [Model Architectures](docs/EN/models/README.md) | [Архитектуры моделей](docs/RU/models/README.md) | Family references (`Gemma 4`, `Qwen3.5`, `Qwen3.8`, ...) |
| [Velri-lib Architecture](velri-lib/docs/EN/architecture.md) | [Архитектура Velri-lib](velri-lib/docs/RU/architecture.md) | Library boundary, graph, storage/K-V, backend registry |
| [CPU & Vulkan Kernels](velri-lib/docs/EN/kernels.md) | [Кернелы CPU и Vulkan](velri-lib/docs/RU/kernels.md) | Multi-ISA C23 CPU & GLSL 460 SPIR-V 1.6 Vulkan |
| [Execution & Sync](velri-lib/docs/EN/execution.md) | [Исполнение и синхронизация](velri-lib/docs/RU/execution.md) | `prepare`, UMA budgets, hybrid CPU+Vulkan, cancellation |

---

## FAQ

- **What language is Velri written in?** Pure C23 behind a C23 public API, with multi-ISA C23 CPU kernels and ahead-of-time compiled GLSL 460 → SPIR-V 1.6 Vulkan compute shaders. Velri is **not** written in Rust and does **not** require CUDA.
- **Does Velri need a shader compiler, LLVM, or Python at runtime?** No. `glslc`/`glslangValidator` is a build-time tool only (and not needed at all for CPU-only builds); shipped binaries have zero runtime compiler, Python, or PyTorch dependencies.
- **What quantization format does Velri target?** **VTQ** (*Velri Trellis Quant*, `.vtq` v2) developed in [velri-inference/vtq-research](https://github.com/velri-inference/vtq-research). VTQ supersedes earlier `LTQ` and `.liqk` research prototypes, delivering strictly lower teacher-forced KLD than EXL3 and GGUF across `1.5–6.0 bpw` with `16×256` supertiles shared across CPU (`base`/`avx2`/`avx512`, `0 B` scratch) and GPU (`0 B` VRAM scratch CoopMat F16).
- **Can I use the compute library without the full engine?** Yes — [`velri-lib`](https://github.com/velri-inference/velri-lib) builds and installs standalone as `VelriLib::velri` (`find_package(VelriLib 0.7.0 EXACT CONFIG REQUIRED)`).

---

## License & Citation

Licensed under the **[MIT License](LICENSE)**. If you reference Velri in code, benchmarks, or papers, see [`CITATION.cff`](CITATION.cff).
