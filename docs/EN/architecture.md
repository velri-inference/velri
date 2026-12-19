# Velri Engine Architecture and Stack

[Русский](../RU/architecture.md)

**Velri** owns the model and inference layer: loading model checkpoints and weights, composing architectures from reusable blocks, resolving placement rules, tokenizing, formatting chat templates, and managing sessions and generation. All computation, kernel launch graphs, and device backends live inside **`velri-lib/`** ([velri-lib/docs/EN/architecture.md](../../velri-lib/docs/EN/architecture.md)).

**Status:** `VelriLib::velri` (`v0.7.0`, 20 pure MatOps + `VELRI_OP_CUSTOM`, 15 semantic regions, multi-ISA C23 CPU + GLSL 460 / Vulkan 1.3 with 172 SPIR-V pipelines, DAG barrier elision, persistent captured decode graphs, FlashDecoding Split-KV, streaming `SPARSE_INDEX_TOPK`, on-the-fly `freq_mode` RoPE, and shared cross-plan WEIGHT/STATE arenas), streaming C23 JSON + cascading placement (`src/json/`, `src/config/`), engine-internal reusable blocks (`src/blocks/`), auto-discovered plug-in weight formats (`src/formats/exl3/`), spec-compliant pure-C23 tokenizer (`src/tokenizer/`), 4-level hybrid layers & architectures (`src/models/`: `gpt2`, `llama`, `gemma`, `qwen4`), public C23 engine runtime (`include/velri/velri.h`, `src/runtime/`), and UNIX CLI / OpenAI HTTP+SSE server (`apps/`) are implemented and verified by 21 CTest suites and `tools/check_architecture.py`.

---

## 1. Request Path from Model to Output

```mermaid
flowchart TD
    Files["Model files / directory + JSON config"] --> Model["Model: weights, topology & tokenizer"]
    Model --> Blocks["Engine blocks (Attention/QSA, GDN, MLP/MoE, HC, PLE)"]
    Blocks -->|"velri-lib C23 API"| Graph["velri-lib operation & region graph"]
    Graph --> Prepare["Preparation: AOT kernels, memory plan, weight packing"]
    Devices["Device config and limits"] --> Prepare
    Prepare --> Program["Program: split decode/prefill plans (shared weights + state)"]
    Program --> Step["Session / BatchEngine step (tokens + sequence state)"]
    Step --> Backends["velri-lib backends: CPU / Vulkan / future"]
    Backends --> Out["Logits / sampled tokens + updated state"]
```

1. **Loading (`Model`):** detect format plugin (`src/formats/<name>/`), parse model metadata & sibling `config.json`/`tokenizer.json`/`chat_template.jinja`, validate weight storage, and map native tensor names to canonical HuggingFace names.
2. **Computation description:** a declarative architecture (`src/models/arch/`) composes the model from reusable layers (`src/models/layers/`) and backend-agnostic blocks (`src/blocks/`), emitting pure MatOps, semantic regions, and explicit state accesses into a `velri-lib` graph.
3. **Preparation (`Program`):** given JSON placement, workload limits (`max_ctx`, `prefill_chunk_size`, `kv-quantization`), and available devices, `velri-lib` validates op/region support, selects AOT kernels, packs weights, computes the liveness memory & transfer plan, and prepares split decode (`max_t=1`) and prefill (`max_t=chunk`) plans sharing weights and state with zero duplication.
4. **Execution (`Session` / `BatchEngine`):** each session owns mutable KV/GDN/conv state and execution slots; one `Model` and one `Program` are shared across multiple sessions with `0 B` hot-path allocations.

### Strict Layer Hierarchy & Directory Layout

Every layer boundary is automatically enforced by `tools/check_architecture.py` in CTest:

| Directory | Responsibility & Boundary |
| :--- | :--- |
| `apps/` (`apps/cli/`, `apps/oai/`) | UNIX CLI (`velri inspect`, `velri serve`) and zero-dependency OpenAI HTTP/1.1 + SSE server (`velri_oai`: HF Jinja2, `reasoning_content`, `tool_calls`, `/tokenize`, `/detokenize`, paged-KV batching). Includes **only** public `include/velri/*`. |
| `include/velri/` | Public C23 engine API (`velri.h`, `json.h`): `Context`, `Model`, `Program`, `Session`, `BatchEngine`, `Cancel`, `Tokenizer`, `Config`. |
| `src/blocks/` | Engine-internal (`blocks.h`, never public), 100% backend- and model-agnostic reusable blocks (`norm`, `embedding`, `attention`/QSA, `gdn`, `mlp`/MoE, `hyper_conn`, `ple`, `lm_head`, `pre_norm`), named `velri_manifest`, `velri_model_builder`, KV-cache sizing, and format hooks over public `velri_lib/*`. |
| `src/models/` | Declarative architectures (`arch/{gpt2,llama,gemma,qwen4}.c`), reusable hybrid layers (`layers/{gdn_layer,qsa_layer}.c`), and metadata helpers (`layers.{h,c}`, on-the-fly RoPE frequency generation). |
| `src/config/`, `src/json/` | Zero-dependency RFC 8259 streaming JSON scanner (`json.c`) and cascading placement resolver (`placement_resolve.c`, `config_parse.c`, `inspect.c`). |
| `src/formats/` | Auto-discovered weight container plugins (`src/formats/<name>/`, built-in `exl3/`). Test-only formats live in `tests/formats/` and never link into `velri_engine`. |
| `src/tokenizer/` | Spec-compliant multi-model pure-C23 tokenizer (`BPE`, Viterbi `Unigram`, `WordPiece`, `WordLevel`; `formats/{hf,sentencepiece,tiktoken}.c`; vendored Oniguruma + utf8proc; trust-aware `velri_tokenize`). |
| `src/runtime/` | Dual-plan zero-duplication runtime (`context`, `model`, `program`, `session`, `batch`, `weights`, `sampler`). |
| `velri-lib/` | Standalone C23 computation library (`VelriLib::velri`, `v0.7.0`): graph + 20 MatOps + 15 regions + liveness planner + symmetric Lego-brick backends (`cpu`, `vulkan`), zero model concepts ([details](../../velri-lib/docs/EN/architecture.md)). |

Shared blocks never branch on model-family names and contain zero backend-specific code. One shared CPU worker pool (`velri_pool`) belongs to the `velri-lib` context.

### Weight Format Plug-In Contract (`src/formats/<name>/`)

Adding a new weight container format (for example GGUF) requires adding **one self-contained directory** `src/formats/<name>/` with zero edits anywhere else in the engine:

1. **CMake auto-discovery:** CMake scans `src/formats/*/` into `velri_engine` (and test-only `tests/formats/*/` into `velri_test_formats`), generates `formats.h` registering `velri_format_<name>_vtable()`, includes optional per-format `format.cmake` (for custom kernel/shader rules) and `tests.cmake`, and excludes `test_*.c` from library globs.
2. **Canonical HuggingFace tensor names:** model architectures (`src/models/arch/`) use canonical HuggingFace names (`model.layers.N.self_attn.q_proj.weight`, etc.) exclusively. Each format maps native names internally (`canonical_name`, `find_tensor`, `tensor_at`, `detect_from_tensors`).
3. **Typed metadata & typed tokenizer source:** formats populate `velri_model_desc` in `read_desc` and supply tokenizer data via `velri_format_metadata.tokenizer_source` (`velri_tokenizer_source`) or sibling HF tokenizer files.
4. **Mandatory pure-MatOp fallback for `VELRI_OP_CUSTOM`:** quantized formats probe per-device provider support (`velri_format_device_supports_graph`) and MUST provide a pure-MatOp fallback (`LINEAR`/`GATHER`/`FWHT`, dequantizing at load/bind time via `materialize_weight`) whenever any consumer compute device lacks a provider.
5. **Built-in EXL3 plugin (`src/formats/exl3/`):** reads single- and multi-shard HuggingFace `.safetensors` EXL3 directories (`model.safetensors.index.json`, `config.json`, `tokenizer.json`, `chat_template.jinja`) with `2–8 bpw` trellis quantization (`H256` Hadamard + `exl3_ref.c` reference), **24** GLSL 460 SPIR-V Vulkan CoopMat/decode shaders (`exl3_linear.comp`, `exl3_moe.comp`, `exl3_gated.comp`), multi-ISA C23 CPU kernels (`base`/`avx2`/`avx512`/`avx512vnni`), packed routed MoE, fused gated linear, quantized ring `embed_tokens`, and on-demand `store: "disk"` row reads (`exl3_embeddings.c` + `velri-lib/src/platform/rows.c`).
6. **Disk tables:** `disk_query_table` reports dimensions and, at prepare time, a path, byte layout and optional row locator and in-place decoder. Inspect needs only dimensions and accounting. The program owns one reader for all tables. `velri-lib/src/platform/rows.c` opens files, schedules reads and drains outstanding work even on error. Session and batch use the same contract. Missing and out-of-range IDs produce zero rows; short reads are I/O errors. `disk.io-threads` limits the random-read pool (default 8, maximum 16 including the caller; 1 disables helpers). The first batch probes available parallelism. Subsequent reads use the table’s last successful per-row cost and the pool’s smoothed wakeup latency to select the active reader count. Single rows stay on the caller. This is separate from `disk.prefetch-mib` for mmap weight binding. Disk weight rows require `O_DIRECT` on Linux or `FILE_FLAG_NO_BUFFERING` on Windows, with no buffered retry. One aligned page per configured reader including the caller (32 KiB at 8 × 4 KiB) is reserved per program and counted in program and batch `ram_staging_bytes`, including dry runs. Sessions serialize submissions to the shared pool, which can read independent rows concurrently. This policy does not apply to metadata or loading weights placed in RAM/VRAM.

Stream inputs. Mark inputs with `velri_graph_stream_input` before preparation and bind borrowed tables and IDs with `velri_slot_bind_rows`. Aligned slot staging is budgeted separately from DMA in `ram_staging_bytes`. With at most one urgent row, helpers may prepare late rows during independent computation. A single fence precedes the first late consumer. Transfer-first inputs are eager. Bulk urgent prefixes and insufficient workers use synchronous reads. Errors and cancellation drain the reader before returning.

---

## 2. Building and Integrating `velri-lib`

The engine and `velri-lib/` live in one Git repository and build together without submodules or network downloads. `velri-lib/` also builds, tests, and installs standalone.

```sh
# Integrated build of Velri + velri-lib and full test suite (21 CTest targets)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DVELRI_BACKENDS="cpu;vulkan"
cmake --build build -j
ctest --test-dir build --output-on-failure

# Standalone library build
cmake -S velri-lib -B build-lib -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build build-lib -j
ctest --test-dir build-lib --output-on-failure
```

Verify the installed `VelriLib 0.7.0 EXACT` package boundary:

```sh
cmake --install build/velri-lib --prefix /tmp/velri-lib-install
cmake -S . -B build-pkg -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVELRI_LIB_SOURCE_DIR= -DCMAKE_PREFIX_PATH=/tmp/velri-lib-install
cmake --build build-pkg && ctest --test-dir build-pkg --output-on-failure
```

---

## 3. Languages, Tooling, and Dependencies

- **C23 strict** (`-std=c23 -Wall -Wextra -Wpedantic -Werror -fno-fast-math`) across public headers, engine, apps, backends, and portable multi-ISA CPU kernels.
- **GLSL 460 → SPIR-V 1.6** — Vulkan 1.3 compute shaders compiled ahead of time on the build host via `glslc` (shaderc) or `glslangValidator` (`glslang-tools`) and validated with `spirv-val --target-env vulkan1.3`.
- **Zero runtime compiler, Python, PyTorch, CUDA, or Rust dependencies.** All `.spv` binaries are embedded as C arrays at build time.

| Task | Tool / Library | Status | Where Used |
| :--- | :--- | :--- | :--- |
| Vulkan shader compilation | `glslc` (shaderc) or `glslangValidator` (glslang) | Active (build time only) | AOT `.comp`/`.glsl` → SPIR-V 1.6 when `vulkan` is in `VELRI_BACKENDS` |
| SPIR-V validation | `spirv-val` (SPIRV-Tools) | Active (build / CI only) | Validates every `.spv` against `--target-env vulkan1.3` |
| Vulkan declarations | Vulkan-Headers | Active (Vulkan only) | Dynamic runtime loader inside `velri-lib/src/platform/` (`libvulkan.so.1` / `vulkan-1.dll`) |
| JSON parsing | Built-in zero-dependency C23 scanner (`include/velri/json.h`, `src/json/json.c`) | Active | Config, model metadata, and OAI HTTP requests (`0 B` heap allocs) |
| Tokenizer Unicode & regex | Vendored pure-C [utf8proc v2.10.0](https://github.com/JuliaStrings/utf8proc) (MIT) + pruned UTF-8 [Oniguruma v6.9.10](https://github.com/kkos/oniguruma) (BSD-2-Clause) | Active | Built into `src/tokenizer/` (offline, zero external runtime libs) |
| HTTP/1.1 + SSE + Jinja2 | Built-in zero-dependency C23 (`apps/oai/`) | Active | OpenAI-compatible server + HF-compatible Jinja2 engine |
| Tests & checks | CTest (`21` targets) + `tools/check_architecture.py` | Active | Architecture boundaries, backend conformance, parity, sanitizer & fuzz suites |

CPU-only builds (`-DVELRI_BACKENDS="cpu"`) require only CMake, Ninja, and Clang 18+ or GCC 14+ — no Vulkan SDK or shader compiler.
