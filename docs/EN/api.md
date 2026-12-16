# Public C API, CLI, and OpenAI HTTP/SSE Server

[Русский](../RU/api.md)

This document describes the public **C23 engine API** (`include/velri/`) and the standalone applications built strictly on top of it (`apps/cli/`, `apps/oai/`). Internal computation, backends, and graphs belong to `velri-lib` ([velri-lib/docs/EN/architecture.md](../../velri-lib/docs/EN/architecture.md)).

---

## 1. Core C API Objects (`include/velri/velri.h`)

Applications link `velri_engine` directly without pulling in the CLI or HTTP server. Long-lived objects are opaque C handles with paired create/destroy functions and parent-before-child BUSY guards:

| Object | Responsibility and Lifetime |
| :--- | :--- |
| `velri_ctx` | Owns the `velri-lib` device context, CPU worker pool, and thread-local `velri_ctx_last_error`. Must outlive all dependent objects. |
| `velri_model` | Holds model descriptor (`velri_model_desc`), weight container/bindings, and tokenizer metadata. Shared across programs and sessions. |
| `velri_program` | Immutable validated execution plan (split decode `max_t=1` + prefill `max_t=chunk` plans sharing weights and state) with memory report (`velri_program_memory_report`) and dry-run `inspect`. |
| `velri_session` | Mutable per-sequence state (KV/GDN/conv/indexer pools), execution slots (`0 B` hot-path allocs), zero-alloc sampler, and O(delta) prefix reuse (`velri_session_common_prefix` / `velri_session_rewind_to`). |
| `velri_batch_engine` | Shared paged-KV block pool with O(1) LRU prefix-block caching, zero-copy cross-request block deduplication, and ragged continuous batching (`velri_batch_seq_alloc` / `velri_batch_step`). |
| `velri_tokenizer` | Pure-C23 spec-compliant tokenizer (`velri_tokenizer_load_from_file`, `velri_tokenizer_load_from_model`, `velri_tokenize` with untrusted `velri_byte_range` anti-injection spans, streaming `velri_tokenizer_decode_piece`). |
| `velri_cancel` | Lock-free cancellation token for interrupting long prefills or disconnected HTTP clients safely. |

Public headers never expose `VkBuffer`, SIMD intrinsics, or third-party types. A stable binary ABI is not promised in v0.x.

### Loading & Preparing Models
- **From a checkpoint file or directory:** `velri_model_load_file(ctx, path, &model)` auto-detects registered format plugins (`src/formats/exl3/` supports both multi-shard checkpoint directories and single `.safetensors` files).
- **Synthetic / manual weights:** `velri_model_create_synthetic` + `velri_model_bind_weight` by canonical HuggingFace name (`VELRI_TYPE_F32`, `F16`, `BF16`, `W8A8` with `.weight` + `.weight_scale`).
- **Context & placement:** `velri_ctx_create_from_json` configures `backends.<name>` (e.g. CPU threads/variant); `velri_program_prepare` validates placement, computes memory plan, supports `dry_run = true` (zero device allocations or weight I/O), and reports live load progress via `velri_prepare_progress_fn`.

---

## 2. Buffer Ownership, Synchronicity, and Cancellation

- **Synchronous `step`:** `velri_session_step` is synchronous to the caller (while `velri-lib` backends execute asynchronously internally); caller input buffers live until return, borrowed logit views live until the next mutating call on that session.
- **Zero hot-path allocations:** `res.last_step_allocs == 0` during prefill and decode steps.
- **Errors & cancellation:** all functions return `velri_rc` codes without calling `abort`/`exit` or `longjmp`. Cancellation after a step has accepted GPU work drains all in-flight device commands before releasing memory and requires `velri_session_reset` if state may have been mutated.

---

## 3. Tokenizers & HF-Compatible Chat Templates

- **Tokenizer (`src/tokenizer/`):** implements all 4 HF models (`BPE`, Viterbi `Unigram`, `WordPiece`, `WordLevel`), 13 normalizers, 11 pre-tokenizers, 10 decoders, and `SentencePiece` `.model` / `tiktoken` / HF `tokenizer.json` loaders (vendored Oniguruma + utf8proc; 0 mismatches vs HF `tokenizers` across 40 tokenizers).
- **Trust-aware anti-injection (`velri_tokenize`):** chat templates produce trust-annotated spans (`oai_tbuf`), marking template framing as `trusted` and user/tool/message text as `untrusted`. Special control tokens (`<|im_end|>`, `<think>`, `<tool_call>`, etc.) are only matched in trusted spans, preventing prompt-injection spoofing of control tokens.
- **Jinja2 engine (`apps/oai/oai_jinja.c`):** full HuggingFace `apply_chat_template`-compatible Jinja2 evaluator (`trim_blocks=True`, `lstrip_blocks=True`, `loopcontrols`, macros/call, `tojson`, `strftime_now`, `raise_exception`, stack-budget & recursion DoS guards), verified byte-identically against Python `jinja2` on 9 real HF templates (`Qwen2.5`, `Qwen3`, `Qwen4`, `Llama 3.1/3.2`, `Mistral`, `Gemma 3`, `DeepSeek-R1`, `Phi-4`, `ChatML`).

---

## 4. UNIX CLI (`velri`) & OpenAI HTTP/SSE Server (`velri_oai`)

### CLI Commands (`apps/cli/`)
```sh
./build/velri inspect                          # list detected devices (or --json)
./build/velri inspect -c config.json [--json]  # dry-run placement, topology & memory plan
./build/velri serve -c config.json [--port N]  # start OpenAI-compatible HTTP/1.1 + SSE server
```
Supports `-c -` for stdin config, strict `stdout`/`stderr` separation, live weight-load progress bar, load timings breakdown, hardware dashboard, and per-request Prefill/Decode/TTFT logs.

### OpenAI-Compatible Server Endpoints (`apps/oai/`)

| Endpoint | Method | Capabilities |
| :--- | :---: | :--- |
| `/v1/chat/completions` | `POST` | Full OpenAI chat schema: all 5 roles (`system`/`developer`/`user`/`assistant`/`tool`), multimodal text content parts, `tools`, `tool_choice`, `messages[].tool_calls`, `messages[].tool_call_id`, `messages[].reasoning_content`, `chat_template_kwargs`, `reasoning_effort`, streaming SSE (`stream: true`, `stream_options.include_usage`), stop sequences, deterministic `seed`, KV prefix reuse (`prompt_tokens_details.cached_tokens`), and paged-KV continuous batching (`max-concurrent-requests > 1`). |
| `/v1/completions` | `POST` | Raw prompt completions (sync & SSE), stop sequences, sampling params, KV prefix reuse. |
| `/v1/models` | `GET` | Lists loaded model ID and metadata. |
| `/tokenize` | `POST` | Tokenizes UTF-8 text with optional `add_special`, `parse_special`, and `with_pieces`. |
| `/detokenize` | `POST` | Decodes token IDs with optional `skip_special_tokens`. |
| `/health` | `GET` | Readiness health probe (`200 OK`). |

### Reasoning (`reasoning_content`) & Tool Calling (`tool_calls`)

- **Thinking / Reasoning (`<think>...</think>`):**
  - Automatically tracks both prompt-opened `<think>` (e.g., Qwen3/Qwen4 templates with `enable_thinking: true`) and model-emitted `<think>...</think>` — handling both `special: true` tag tokens and literal BPE text tokens.
  - Emits reasoning text into `message.reasoning_content` (non-streaming) and `delta.reasoning_content` (SSE streaming), trimming leading newlines after `</think>` before normal `content`.
- **Tool Calls (`<tool_call>...</tool_call>`):**
  - Active on `/v1/chat/completions` when `tools` is supplied and `tool_choice` is not `"none"` (outside `<think>` blocks; disabled when `tools` is omitted so literal `<tool_call>` text in regular chat is untouched).
  - Parses both **standard JSON** (`{"name": "...", "arguments": {...}}` or JSON-string arguments, e.g. Qwen2.5/Qwen3/Hermes) and **Qwen4 / Qwen3.5 XML** (`<function=name><parameter=k>v</parameter></function>`, reconstructing JSON numbers/booleans/arrays/objects and escaping strings), handling both `special: true` and literal `<tool_call>`/`</tool_call>` tags.
  - Emits structured OpenAI `message.tool_calls` (with `content: null` when no text preceded the call) / SSE `delta.tool_calls` (`index`, `id`, `type: "function"`, `function: {name, arguments}`), sets `finish_reason: "tool_calls"`, and falls back gracefully to `content` on malformed or `max_tokens`-truncated blocks without losing tokens.

### Benchmark & Profiling Tools (`-DVELRI_BUILD_BENCHMARKS=ON`)
- `bench_session` (`--roofline`), `bench_exl3`, `bench_cpu`, `bench_vulkan`
- `profile_session` (`-DVELRI_BUILD_PROFILER=ON`) + `tools/profile/summarize.py` for per-op Vulkan GPU timestamp and CPU dispatch breakdowns.
