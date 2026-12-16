# Velri Documentation

[Русский](../RU/README.md)

**Velri** (`v0.2.0`) is a native neural-network inference engine for Linux, Windows, and Android, designed to run large dense, hybrid, and Mixture-of-Experts models whose weights exceed GPU memory via explicit placement, CPU+GPU offloading, and zero-copy NVMe `store: "disk"` streaming. The implementation language is **C23** behind a public C23 API, with zero Python, PyTorch, CUDA, LLVM, or runtime shader-compiler dependencies. The built-in backends are **CPU** (portable multi-ISA C23 kernels) and **Vulkan** (AOT GLSL 460 → SPIR-V 1.6 compute shaders).

Computation, kernel launch graphs, and device backends live in **`velri-lib/`** inside this repository. Documentation is split without duplication: library internals live in `velri-lib/docs/EN/`, while engine, model, server, and benchmark docs live here.

---

## What Works Today

- **Velri Engine (`velri_engine`):** loads models through an auto-discovered one-directory format plug-in contract (`src/formats/<name>/`, built-in **EXL3** multi-shard `.safetensors` plugin with `2–8 bpw` trellis quantization, **24** Vulkan CoopMat/decode shaders, multi-ISA C23 CPU kernels, packed MoE, quantized `embed_tokens`, `store: "disk"` NVMe row streaming, and pure-MatOp fallback), tokenizes via a spec-compliant pure-C23 tokenizer (`BPE`, Viterbi `Unigram`, `WordPiece`, `WordLevel`, SentencePiece `.model`, `tiktoken`, HF `tokenizer.json` via vendored Oniguruma + utf8proc with trust-aware special-token defense), and runs **`GPT-2`**, **`Llama` (`Llama 2/3`, `Mistral`, `Qwen2/2.5/3`)**, **`Gemma` (`Gemma 2/3`)**, and **`Qwen4` (`qwen4` / `qwen4_moe` with `GDN`, `QSA`, `MoE`, `Hyper-Connections`, and disk-streamed `PLE`)** across CPU, Vulkan, and hybrid CPU+GPU placements with F16 KV cache by default, `prefill-chunk-size = 512` default, on-the-fly `1M+` ctx RoPE, and independent concurrent sessions. [Runtime API](api.md)
- **Standalone Server & UNIX CLI (`apps/oai/`, `apps/cli/`):** `velri_oai` provides a zero-dependency OpenAI-compatible HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`, full HF-compatible Jinja2 chat templates, `<think>` → `reasoning_content`, `<tool_call>` → `tool_calls` [JSON & Qwen4 XML], KV prefix caching, paged-KV continuous batching, client-disconnect cancellation, and per-request Prefill/Decode timings); `velri` provides `velri serve` and `velri inspect` (plain text or `--json`).
- **Computation Library (`VelriLib::velri`, `v0.7.0`):** consumers link `VelriLib::velri` and include `<velri_lib/velri_lib.h>` for **20 pure MatOps** + `VELRI_OP_CUSTOM`, **15 semantic region emitters**, liveness scratch planning, multi-ISA C23 CPU kernels, and the modular Vulkan 1.3 GLSL 460 → SPIR-V 1.6 backend (**172** pipelines, `CoopMat`, FlashAttention-2, Split-KV, streaming `O(1)` `SPARSE_INDEX_TOPK`, captured command-buffer replay, and UVA/ReBAR direct host-KV access). [Architecture and build](architecture.md)

---

## Documentation Map

### Velri Engine (`docs/EN/`)
| Document | Contents |
| :--- | :--- |
| [Architecture & Stack](architecture.md) | Engine pipeline, format plugins, `velri-lib` boundary, build instructions, and dependencies |
| [Blocks & Configuration](blocks-and-config.md) | Model composition from reusable blocks, K/V roles, F16/indexer defaults, and JSON placement schema |
| [Public C API & Server](api.md) | `Context`, `Model`, `Program`, `Session`, `BatchEngine`, errors/cancellation, UNIX CLI (`serve`/`inspect`), and OpenAI HTTP/SSE server (`velri_oai`) |
| [Performance Methodology](performance.md) | How we measure speed (TFLOPS/TOPS, GB/s), ceiling references, and comparison tables |
| [Roadmap](roadmap.md) | Completed stages (0–12 + EXL3, OAI Jinja2/reasoning/tools, 1M-ctx optimization) and upcoming milestones |
| [Glossary](glossary.md) | Terminology specific to Velri, `velri-lib`, kernels, and model architectures |

### Computation Library (`velri-lib/docs/EN/`)
| Document | Contents |
| :--- | :--- |
| [Velri-lib Architecture](../../velri-lib/docs/EN/architecture.md) | Three-layer design, storage/K-V roles, 20 MatOps, 15 regions, backend registry, and RAM transfer bus |
| [Kernels: Multi-ISA C23 & GLSL 460](../../velri-lib/docs/EN/kernels.md) | Multi-ISA C23 CPU kernels (`base`/`avx2`/`avx512`, BF16, VNNI), **172** GLSL 460 → SPIR-V 1.6 Vulkan shaders, and numerical contracts |
| [Execution & Synchronization](../../velri-lib/docs/EN/execution.md) | `prepare`, memory budgets & UMA, hybrid GPU↔RAM↔CPU, UVA/ReBAR, Vulkan sync, cancellation |
