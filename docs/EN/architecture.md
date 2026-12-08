# Velri Engine Architecture and Stack

[Русский](../RU/architecture.md)

**Velri** owns the model and inference layer: loading model files and weights, composing architectures from reusable blocks, resolving placement rules, and managing sessions and generation. All computation, kernel launch graphs, and device backends live inside **`velri-lib/`** ([velri-lib/docs/EN/architecture.md](../../velri-lib/docs/EN/architecture.md)).

**Status:** `VelriLib::velri` (multi-ISA C23 CPU + opt-in GLSL 460 / Vulkan 1.3 with DAG barrier elision, persistent captured decode graphs, FlashDecoding Split-KV, and shared cross-plan WEIGHT/STATE arenas), streaming C23 JSON + cascading placement (`src/json/json.c`, `src/config/placement.{h,c}`), engine-internal reusable blocks & named placement builder (`src/blocks/`), plug-in weight formats (`src/formats/<name>/`, starting with `.vtq` v2), spec-compliant pure-C23 tokenizer (`src/tokenizer/`: `BPE`, `Unigram`, `WordPiece`, `WordLevel`, SentencePiece `.model`, `tiktoken`, HF `tokenizer.json` via vendored Oniguruma + utf8proc), engine layer/architecture composition (`src/models/`: GPT-2, Llama/Qwen2), public C23 engine runtime (`include/velri/velri.h`, `src/runtime/`), and UNIX CLI / OpenAI HTTP/SSE server (`apps/`) are implemented and tested. Further model families and tooling follow in [roadmap.md](roadmap.md).

---

## 1. Request Path from Model to Output

```mermaid
flowchart TD
    Files["Model files + JSON config"] --> Model["Model: weights and topology"]
    Model --> Blocks["Model blocks (MLP, Attention, MoE, GDN)"]
    Blocks -->|"velri-lib C23 API"| Graph["velri-lib operation graph"]
    Graph --> Prepare["Preparation: AOT kernels, memory plan, weight packing"]
    Devices["Device config and limits"] --> Prepare
    Prepare --> Program["Program: immutable execution plan"]
    Program --> Step["Session::step (tokens + sequence state)"]
    Step --> Backends["velri-lib backends: CPU / Vulkan / future"]
    Backends --> Out["Logits / tokens + updated state"]
```

1. **Loading (`Model`):** parse model metadata, validate weight storage, and map tensor names.
2. **Computation description:** a family adapter composes the model from reusable blocks ([blocks-and-config.md](blocks-and-config.md)), emitting operations and explicit state accesses into a `velri-lib` graph.
3. **Preparation (`Program`):** given JSON placement, workload limits (context, batch, memory), and available devices, `velri-lib` validates operation support, selects AOT kernels, packs constant weights, and computes the memory and transfer plan.
4. **Execution (`Session`):** each request owns its token history, mutable state, and execution slots; one `Model` and one `Program` are shared across multiple sessions.

### Responsibility Split and Directory Layout

| Project / Directory | Status | Responsibility |
| :--- | :--- | :--- |
| Velri: `include/velri/` | Implemented | Public C23 engine API (`Context`, `Model`, `Program`, `Session`, `Cancel`) |
| Velri: `src/blocks/` | Implemented | Engine-internal reusable blocks (`norm`, `embedding`, `attention`, `mlp`, `lm_head`, `pre_norm`), named `velri_manifest`, placement builder (`velri_model_builder`), KV-cache sizing, and format hooks over `velri_lib/*` |
| Velri: `src/models/`, `src/config/`, `src/formats/`, `src/tokenizer/` | Implemented | Auto-discovered family adapters (`gpt2`, `llama`), cascading JSON placement, auto-discovered plug-in weight formats (`src/formats/<name>/`), spec-compliant multi-model tokenizer (`BPE`/`Unigram`/`WordPiece`/`WordLevel`, `formats/{hf,sentencepiece,tiktoken}.c`) |
| Velri: `src/runtime/` | Implemented | Dual-plan zero-duplication runtime, sessions, continuous batching (`BatchEngine`), chunked prefill, zero-alloc deterministic sampling |
| Velri: `apps/` | Implemented | UNIX CLI (`apps/cli/`: `velri inspect`, `velri serve`) and zero-dependency OpenAI-compatible HTTP/1.1 + SSE server (`apps/oai/`: `velri_oai`, chat templates, paged-KV batching) |
| Velri: `tests/integration/` | Implemented | Public C API consumer check and installed `VelriLib` package test |
| `velri-lib/` | Implemented | Tensors, graph IR, `builder.h` + region emitters (`velri_region_sdpa`), liveness planner, multi-ISA C23 CPU kernels & GLSL 460 → SPIR-V 1.6 Vulkan shaders, `velri_pool` ([details](../../velri-lib/docs/EN/architecture.md)) |

Shared blocks never branch on model-family names and contain zero device-specific code (no AVX intrinsics, Vulkan calls, or thread pools). The engine and library never create competing CPU thread pools: one shared pool belongs to the `velri-lib` context.

### Weight Format Plug-In Contract (`src/formats/<name>/`)

Adding a new weight container format (for example GGUF or safetensors) requires adding **one self-contained directory** `src/formats/<name>/` (or `tests/formats/<name>/` for test-only formats) with zero edits anywhere else in the engine:

1. **CMake auto-discovery:** CMake scans `src/formats/*/` into `velri_engine` (and scans test-only `tests/formats/*/` into a separate `velri_test_formats` library linked only by tests, never into `velri_engine`/apps), generates `formats.h` registering `velri_format_<name>_vtable()`, includes an optional per-format `format.cmake` for custom kernel/shader build rules (otherwise auto-globbing `*.c` excluding `test_*.c`), and includes an optional `tests.cmake`.
2. **Canonical HuggingFace tensor names:** model architectures (`src/models/arch/`) stay format-agnostic and address weights by canonical HuggingFace names (`model.layers.N.self_attn.q_proj.weight`, etc.). Each format maps its native tensor names to canonical names internally (`canonical_name`, `find_tensor`, `tensor_at`, `detect_from_tensors`; documented in `src/formats/format.h`).
3. **Typed metadata and typed tokenizer source:** formats populate a typed `velri_model_desc` in `read_desc` and can pass a typed `velri_tokenizer_source` (vocab entries with added/special/strip flags, explicit BPE merges, special token IDs, pre-tokenizer/decoder kind, chat template) via `velri_format_metadata.tokenizer_source` with zero JSON. BPE merging requires explicit merge pairs (token scores/ranks are not used). HuggingFace `tokenizer.json` parsing is implemented as one producer of `velri_tokenizer_source`.
4. **Mandatory pure-MatOp fallback for `VELRI_OP_CUSTOM`:** quantized formats that emit `VELRI_OP_CUSTOM` ops probe per-device provider availability (`velri_format_device_supports_graph`) and MUST provide a pure-MatOp fallback (`LINEAR` / `GATHER` / `FWHT`, dequantizing at load/bind time via `materialize_weight`) whenever any consumer compute device lacks a provider (choosing one representation per logical weight across all plans sharing weights). Missing a custom provider never causes `VELRI_RC_ERR_UNSUPPORTED`. **Fallback memory cost:** each fallback-materialized quantized weight occupies a dense F32 buffer (`4 B/element`, ~8–16× compressed VTQ size) per prepared `velri_program` on each store device, plus peak transient host staging equal to the largest materialized tensor during off-host upload; the runtime does not call `release_host_pages` after materialization — `materialize_weight` MAY advise OS eviction of its own clean quantized source mmap pages immediately after dequantizing (`.vtq` does so via `release_host_pages`; otherwise those mmap pages stay mapped until teardown).

---

## 2. Building and Integrating `velri-lib`

The engine and `velri-lib/` live in one Git repository and build together without submodules or network downloads. `velri-lib/` also remains a standalone CMake project that builds, tests, and installs independently.

```sh
# Integrated build of Velri + velri-lib and full test suite
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build build
ctest --test-dir build --output-on-failure

# Standalone library build
cmake -S velri-lib -B build-lib -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build build-lib
ctest --test-dir build-lib --output-on-failure
```

To verify the consumer boundary against an installed `VelriLib 0.7.0 EXACT` package:

```sh
cmake --install build/velri-lib --prefix /tmp/velri-lib-install
cmake -S . -B build-pkg -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVELRI_LIB_SOURCE_DIR= -DCMAKE_PREFIX_PATH=/tmp/velri-lib-install
cmake --build build-pkg && ctest --test-dir build-pkg --output-on-failure
```

---

## 3. Languages, Tooling, and Dependencies

### Languages and standards
- **C23** (`C_STANDARD=23`, `C_STANDARD_REQUIRED=ON`, `C_EXTENSIONS=OFF`) — public headers (`include/velri/`, `include/velri_lib/`), internal backend contract, engine runtime, apps, backends (`LANGUAGES C`), and portable multi-ISA CPU kernels (`base`/`avx2`/`avx512`, ARM64, RISC-V 64).
- **GLSL 460 → SPIR-V 1.6** — Vulkan 1.3 compute shaders compiled ahead of time at build time ([velri-lib/docs/EN/kernels.md](../../velri-lib/docs/EN/kernels.md)).
- **Build tools:** CMake 3.21+, Ninja, **Clang 18+** or **GCC 14+** (sufficient by themselves for CPU-only builds across **Linux** x86-64 / AArch64 / RISC-V 64 / RVV, **Windows** x86-64 / ARM64, **Android** `arm64-v8a` / `x86_64`, and **macOS**); plus Vulkan Headers and `glslc` (shaderc) or `glslangValidator` (`glslang-tools`) + `spirv-val` (`spirv-tools`) when `"vulkan"` is enabled in `-DVELRI_BACKENDS`. See [velri-lib/docs/EN/kernels.md](../../velri-lib/docs/EN/kernels.md).

### Build-time tools vs. runtime dependencies

**The shipped engine requires no shader compiler (`glslc`/`glslang`/`shaderc`), LLVM, Python, PyTorch, or Rust at runtime.** All GLSL 460 → `.spv` compilation runs AOT on the build host and is embedded as C arrays.

| Task | Tool / Library | Status | Where Used |
| :--- | :--- | :--- | :--- |
| Vulkan shader compilation | `glslc` ([shaderc](https://github.com/google/shaderc), Apache-2.0) or `glslangValidator` ([glslang](https://github.com/KhronosGroup/glslang)) | Active (AOT, Vulkan only) | **Build time only (AOT):** `.comp`/`.glsl` → SPIR-V 1.6 `.spv` when `vulkan` is in `-DVELRI_BACKENDS` |
| SPIR-V validation | [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) (`spirv-val`, `spirv-opt`, Apache-2.0) | Active | **Build / CI only:** validate `.spv` against `--target-env vulkan1.3` |
| Vulkan declarations | [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) (Apache-2.0/MIT) | Active | Only when Vulkan backend is enabled in `velri-lib` |
| Vulkan loader | [volk](https://github.com/zeux/volk) (MIT, C) | Planned | Internal Vulkan layer in `velri-lib`; per-device dispatch tables |
| GPU memory allocator | [VMA](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) (MIT, C++/C API) | Planned | Internal to Vulkan backend (`velri-lib` planner owns lifetimes) |
| JSON parsing (config & metadata) | Built-in zero-dependency C23 streaming scanner (`include/velri/json.h`, `src/json/json.c`) | Active | Load time & server requests; 0 B heap allocs, zero JSON on hot paths |
| Tokenizer Unicode & regex | Vendored pure-C [utf8proc v2.10.0](https://github.com/JuliaStrings/utf8proc) (MIT) + pruned UTF-8 [Oniguruma v6.9.10](https://github.com/kkos/oniguruma) (BSD-2-Clause) in `third_party/` | Active | Built into `src/tokenizer/` (offline, zero external runtime libs) |
| HTTP/1.1 + SSE server | Built-in zero-dependency C23 server (`apps/oai/`) | Active | Optional OpenAI-compatible `/v1/chat/completions` & `/v1/completions` server |
| C unit tests & fixtures | CTest + C23 test suites + Python fuzz/parity fixtures (`tools/fuzz_tokenizer.py`) | Active | Automated tests, differential tokenizer fuzzing, and architecture boundary checks |

CPU-only builds never require the Vulkan SDK; disabled backends add zero headers or libraries.

### Optional external baselines
- **Reference BLAS for benchmarks:** BLIS / OpenBLAS as external comparison baselines only, never engine dependencies.

### Dependency rules
- Each integration pins an exact release/commit, checksum, and license notices; fetching is an explicit step so subsequent builds work **offline**.
- Third-party types never appear in public `include/velri/` or `include/velri_lib/` headers.
- Before adopting any library, verify whether it spawns internal threads or relies on mutable global state.
