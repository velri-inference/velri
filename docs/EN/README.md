# Velri Documentation

[Русский](../RU/README.md)

**Velri** is a native neural-network inference engine for Windows, Linux, and Android, designed to run models whose weights may exceed GPU memory. The implementation language is **C23** (behind a public C23 API, with no Python or PyTorch at runtime). The first target backends are **CPU** (portable multi-ISA C23 kernels) and **Vulkan** (GLSL 460 → SPIR-V 1.6 AOT compute shaders compiled at build time).

Computation, kernel launch graphs, and device backends live in **`velri-lib/`** inside this repository. Documentation is split without duplication: library internals live in `velri-lib/docs/EN/`, while engine, model, and benchmark docs live here.

---

## What Works Today

- **Velri Engine (`velri_engine`):** loads models through an auto-discovered one-directory format plug-in contract (`src/formats/<name>/`, starting with single- and multi-shard `.vtq` v2 dense F32/F16/BF16/W8A8 and quantized `vtq.trellis_16x256` with single-source multi-ISA C23 CPU [`base`/`avx2`/`avx512`], `0 B` VRAM scratch Vulkan CoopMat F16 tile-dequantization, and pure-MatOp fallback on backends without custom providers), streams weights off disk via double-buffered `O_DIRECT` with sequential offset sorting and page-cache eviction, tokenizes via a spec-compliant pure-C23 tokenizer (`BPE`, `Unigram`, `WordPiece`, `WordLevel`, SentencePiece `.model`, `tiktoken`, HF `tokenizer.json` via vendored Oniguruma + utf8proc), and executes GPT-2 and Llama/Qwen2 across CPU, Vulkan, and hybrid CPU+GPU placements with chunked prefill, decode, sampling, and independent concurrent sessions. [Runtime API](api.md)
- **Standalone Server & UNIX CLI (`apps/oai/`, `apps/cli/`):** `velri_oai` provides a zero-dependency OpenAI-compatible HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, client-disconnect cancellation, per-request Prefill/Decode timings); `velri` provides `velri serve` (live weight-load progress bar, Model Load Graph, server dashboard, per-request speed logs on `stderr`) and `velri inspect` (hardware/placement/memory reports on `stdout`, plain text or `--json`).
- **Computation Library (`VelriLib::velri`):** consumers link `VelriLib::velri` and include `<velri_lib/velri_lib.h>` for pure MatOps, graph builder + region emitters, liveness scratch planning, multi-ISA C23 CPU kernels, and the modular Vulkan 1.3 GLSL 460 → SPIR-V 1.6 backend (4×16 MiB WC upload ring, `CoopMat`, FlashAttention-2, Split-KV). [Architecture and build](architecture.md)

---

## Documentation Map

### Velri Engine (`docs/EN/`)
| Document | Contents |
| :--- | :--- |
| [Architecture & Stack](architecture.md) | Engine pipeline, `velri-lib` boundary, build instructions, and dependencies (C23, GLSL 460 / SPIR-V 1.6, Vulkan, zero-dep JSON) |
| [Blocks & Configuration](blocks-and-config.md) | Model composition from reusable blocks, K/V roles, and target JSON placement schema |
| [Public C API & Server](api.md) | `Context`, `Model`, `Program`, `Session`, errors/cancellation, UNIX CLI (`serve`/`inspect`), and OpenAI-compatible HTTP/SSE server (`velri_oai`) |
| [Performance Methodology](performance.md) | How we measure speed (TFLOPS/TOPS, GB/s), ceiling references, and comparison tables |
| [Roadmap](roadmap.md) | Milestones from `velri-lib` core and MatOps through regions, C23/GLSL migration, and advanced architectures |
| [Glossary](glossary.md) | Terminology specific to Velri, `velri-lib`, kernels, and target model architectures |
| [Model Architecture Reference](models/README.md) | Family specifications (`Gemma 4`, `Qwen3.5 / Next`, `Qwen3.8-Flash-Next`, etc.; not a list of working models) |

### Computation Library (`velri-lib/docs/EN/`)
| Document | Contents |
| :--- | :--- |
| [Velri-lib Architecture](../../velri-lib/docs/EN/architecture.md) | Three-layer design, storage/K-V roles, operation graph, backend registry, and RAM transfer bus |
| [Kernels: Multi-ISA C23 & GLSL 460](../../velri-lib/docs/EN/kernels.md) | Multi-ISA C23 CPU kernels (`base`/`avx2`/`avx512`, VNNI W8A8), GLSL 460 → SPIR-V 1.6 Vulkan (`CoopMat`, FlashAttention-2), and numerical contracts |
| [Execution & Synchronization](../../velri-lib/docs/EN/execution.md) | `prepare`, memory budgets & UMA, hybrid GPU↔RAM↔CPU, Vulkan sync, cancellation |
