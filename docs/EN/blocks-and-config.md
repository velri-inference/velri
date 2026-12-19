# Model Blocks and Placement Configuration

[Русский](../RU/blocks-and-config.md)

This document covers two coupled parts of the Velri engine layer: composing model architectures from reusable blocks over `velri-lib` operations, and driving device/storage placement and runtime defaults via JSON configuration.

Runnable config examples live in [examples/serve-dense.json](../../examples/serve-dense.json) and [examples/target-schema/](../../examples/target-schema/). Unknown keys or unsupported options fail explicitly at parse/prepare time.

---

## 1. Model Composition Levels

| Level | Examples | What Is Specified |
| :--- | :--- | :--- |
| **Operations, Builder & Semantic Regions** (`velri-lib`, `graph.h` / `builder.h`) | `velri_builder`, **20 pure MatOps** + `VELRI_OP_CUSTOM`, and **15 semantic region emitters** (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`, `STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM`, `SPARSE_INDEX_TOPK`) | Formula, numeric `logical_id` storage, shapes & dtypes, explicit state reads/writes, and canonical hierarchically nested fusible subgraphs |
| **Engine Reusable Blocks & Model Builder** (`Velri`, `src/blocks/blocks.h`) | `velri_model_builder`, `velri_manifest`, format hooks, KV-cache sizing, `norm`, `linear`, `embedding`, `attention` (dense / sliding / latent / QSA sparse), `gdn`, `mlp` (dense / MoE), `hyper_conn`, `ple`, `lm_head`, `pre_norm` | Engine-internal, 100% model- and backend-agnostic subgraphs composed purely from public `velri-lib` MatOps + regions |
| **Engine Layer Helpers** (`Velri`, `src/models/layers.{h,c}`, `src/models/layers/{gdn_layer,qsa_layer}.c`) | `velri_model_params`, `velri_fill_rope_freqs_ex`, `velri_gdn_layer`, `velri_qsa_layer`, placement scopes | Binding engine metadata, on-the-fly RoPE frequencies, and JSON placement scopes onto engine blocks |
| **Declarative Architectures** (`Velri`, `src/models/arch/`) | `gpt2.c`, `llama.c` (Llama 2/3, Mistral, Qwen2/2.5/3), `gemma.c` (Gemma 2/3), `qwen4.c` (Qwen4 dense & `Qwen4-MoE`) | Full layer schedule, canonical HF weight mapping, auxiliary branches (`PLE`, `HC`, `QSA`, `GDN`) |

Reusing a block reuses its **computation structure**: weights and state are never shared implicitly — shared ownership is always declared explicitly. Shared blocks contain zero family-name branches and zero backend names.

### Example: `GatedMLP` standalone and inside `MoE`

```text
input ──► Linear(gate) ──► Activation ──┐
                                        × ──► Linear(down) ──► output
input ──► Linear(up)   ─────────────────┘
```

The same block acts as a standalone dense FFN or as routed/shared experts inside `MoE`.

### Example: Hybrid `Qwen4-MoE` Architecture (`GDN` + `QSA` + `MoE` + `HC` + `PLE`)

```text
gdn_layer = GDNLayer(mixer = GatedDeltaNet(...), ffn = MoE(router, routed + shared), hc = HyperConnections(4))
qsa_layer = QSALayer(mixer = Attention(QSA streaming Top-K indexer + sparse SDPA), ffn = MoE(...), hc = HyperConnections(4))
layers    = Repeat([gdn_layer, gdn_layer, gdn_layer, qsa_layer], 10)  # 40 layers + disk-streamed PLE
```

### Attention Decomposition & State Storage

Attention separates five independent concerns:
1. **Input acquisition (`Q`, `K`, `V`)** — dense/quantized projections, shared buffers, or derived keys.
2. **Positional transform** — `RoPE` / partial `p-RoPE` (`HALF` or `INTERLEAVED`), automatically executed on the fly (`freq_mode = true`, FMA-free 12-bit exact split using `528 B` instead of `512 MiB` at `1M` context) whenever the model uses auto-generated RoPE.
3. **History selection** — full causal context, ring sliding window, or **QSA streaming sparse indexer** (`VELRI_REGION_SPARSE_INDEX_TOPK`, `O(1)` memory instead of `O(chunk × max_blocks)`).
4. **Attention core** — scaling, causal/sliding/sparse masks, `softcap`, GQA/MQA, FlashAttention-2 prefill, Split-KV decode.
5. **State storage** — separate K/V, latent KV, compressed F16 `idx_k_pool`, or fixed-size recurrent `GDN`/conv states.

---

## 2. JSON Placement & Runtime Configuration

Configuration is parsed once at load time via `include/velri/json.h` and resolved into a flat placement plan (`src/config/placement_resolve.c`). Kernels never see JSON.

### Placement Fields & Storage Locations

Any node in the `model` tree accepts three inheritable placement keys:
- **`store`** — persistent storage location:
  - `vram:<index>` — device VRAM of the N-th non-host accelerator (`vram:0`, …)
  - `ram:0` — host RAM (direct UVA/ReBAR zero-copy read by Vulkan shaders for KV cache & `idx_k_pool`!)
  - `disk` — direct row streaming (requires unbuffered I/O; bounded staging in RAM), supported for massive lookup tables (`input-layer` and `ple.table`)
- **`compute`** — compute backend device for decode (and default for prefill), formatted as `<backend>:<index>` (`cpu:0`, `vulkan:0`, …).
- **`prefill-compute`** *(optional)* — separate compute device for prefill (`<backend>:<index>`).

Storage locations and compute backends are strictly validated: passing a backend name to `store` or a storage name to `compute` returns an explicit error.

Pure storage scopes — **`input-layer`**, **`kv-cache`**, **`ple.table`**, and **`attention.indexer.keys`** — accept only `store`.

### Cascading Inheritance & Special Rules

1. `store`, `compute`, and `prefill-compute` inherit down the `model` tree.
2. Under `hidden-layers`, layer selectors (`"N"`, `"N-M"`, or comma-separated lists) accept the same component subtree.
3. **Precedence (highest to lowest):**
   - deepest matching node inside a matching layer selector (e.g., `hidden-layers → "37-39" → moe → routed-experts`);
   - deepest matching node directly under `hidden-layers`;
   - defaults at the `model` root.
4. **`indexer.keys` → `kv-cache` inheritance:** for `QSA` layers, the tiny fixed-size `idx_conv_state` (`~1.5 KiB`) stays in `indexer` scope (VRAM), while the sequence-length `O(max_ctx)` `idx_k_pool` belongs to `attention.indexer.keys`. If neither `indexer.keys` nor `indexer` sets an explicit `store`, **`indexer.keys` automatically inherits `attention.kv-cache.store`** before falling back to `attention`/`hidden-layers`/`model` — so placing `kv-cache` in `ram:0` automatically moves `idx_k_pool` to RAM as well (saving `640 MiB`–`1.25 GiB` VRAM at `1M` context)!

### Example: `Qwen4-35B-A3B` EXL3 at `1M` Context on a 16 GB GPU

```json
{
  "model": {
    "path": "/path/to/Qwen4-35B-A3B/EXL3-3.17-BPW/",
    "compute": "vulkan:0",
    "store": "vram:0",
    "input-layer": { "store": "disk" },
    "ple": { "table": { "store": "disk" } },
    "hidden-layers": {
      "attention": {
        "kv-cache": { "store": "ram:0" }
      }
    },
    "sampling": { "temperature": 0.6, "top-p": 0.95, "top-k": 20, "min-p": 0.0 }
  },
  "chat-template": {
    "kwargs": { "enable_thinking": true }
  },
  "context": {
    "size": 1048576
  },
  "kv-quantization": {
    "k-bits": 16,
    "v-bits": 16
  }
}
```

### Runtime Defaults & Precision Settings

- **Context & prefill chunk (`context`):**
  - `"context": {"size": N}` sets `max_ctx` (0 or omitted → model `max_position_embeddings`).
  - `"context": {"prefill-chunk-size": N}` (or `backends.vulkan.prefill-chunk-size`) defaults to **`min(max_ctx, 512)`**, saturating GPU CoopMat prefill while keeping VRAM scratch compact (`~64 MiB` on Qwen4-35B).
- **KV cache & indexer precision (`kv-quantization`):**
  - Default is **F16 (`"k-bits": 16, "v-bits": 16`)** — halves KV state and `idx_k_pool` memory relative to F32 while keeping attention inputs/outputs in F32.
  - Set `{"k-bits": 32, "v-bits": 32}` to force full-precision F32 KV storage (and F32 `idx_k_pool`).
- **Attention mechanism (`attention-mechanism`):** `"auto"` (default; backends choose FlashAttention / CoopMat FA2 / Split-KV / sparse QSA) or `"latent-kv"`.
- **Backend options (`backends.<name>`):**
  - `backends.cpu`: `threads` (`0` = auto physical cores minus `reserve-cores`), `reserve-cores` (default `1`), `variant` (`auto`/`base`/`avx2`/`avx512`), `affinity` (`auto`/`none`/`required`).
  - `backends.vulkan`: `prefill-matmul-bits` (`16` default for CoopMat F16 prefill matmul with F32 accumulation; `32` for strict F32), `prefill-attention-bits` (`32` default compensated FA2; `16` for uncompensated F16 FA2 with F16 KV).
- **Server & chat template (`server`, `chat-template`):** listen `host`, `port`, `max-concurrent-requests`, `model-id`, `chat-template.name`/`override`, and default `chat-template.kwargs` (e.g., `{"enable_thinking": true}`).
