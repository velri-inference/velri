# Model Blocks and Placement Configuration

[Русский](../RU/blocks-and-config.md)

This document covers two coupled parts of the Velri engine layer: composing model architectures from reusable blocks over `velri-lib` operations, and driving device placement via JSON configuration.

**Status:** runnable dense config lives in [examples/serve-dense.json](../../examples/serve-dense.json). Aspirational target-schema examples live in [examples/target-schema/example-dense.json](../../examples/target-schema/example-dense.json) and [examples/target-schema/example-moe.json](../../examples/target-schema/example-moe.json) (unimplemented scopes and options are rejected at parse time with `VELRI_RC_ERR_UNSUPPORTED`).

---

## 1. Model Composition Levels

| Level | Examples | What Is Specified |
| :--- | :--- | :--- |
| **Operation, Graph Builder & Region Emitters** (`velri-lib`, `graph.h` / `builder.h`) | `velri_builder`, `velri_b_set_devices`, MatOps (`Linear`, `BatchedLinear`, `RMSNorm`, `LayerNorm`, `RoPE`, `Gather`, `FWHT`, `QuantizeRow`), and 9 semantic region emitters (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`) | Formula, numeric `logical_id` storage, input/output shapes & dtypes, explicit state reads/writes, and canonical hierarchically nested fusible region subgraphs |
| **Engine Reusable Blocks & Model Builder** (`Velri`, `src/blocks/blocks.h`) | `velri_model_builder`, `velri_manifest`, format hooks, KV-cache sizing, `norm`, `linear`, `embedding`, `attention` (`dense`/`latent`), `mlp`, `lm_head`, generic `pre_norm` | Engine-internal model- and backend-agnostic subgraphs composed purely from public `velri-lib` MatOps + region emitters (emitting `QKV_PROJ`, `MULTI_LINEAR`, `ROPE_QK`, `SDPA`, `GATED_MLP`, `GATED_ACT`, `ADD_RMSNORM`, `NORM_QUANT`, and `LINEAR_RESIDUAL` where structurally eligible) |
| **Engine Layer Helpers** (`Velri`, `src/models/layers.{h,c}`) | `velri_model_params`, `velri_pre_norm_layer_desc`, `velri_lm_head_desc`, placement scopes (`input-layer`, `hidden-layers`, `attention`, `kv-cache`, `dense-mlp`, `lm-head`) | Binding engine model metadata and JSON placement scopes onto engine blocks |
| **Architecture** (`Velri`, `src/models/arch/`) | `GPT-2`, `Llama`, `Qwen3.5`, `Qwen3.8-Flash-Next`, `Gemma 4` | Full layer schedule, weight mapping, auxiliary branches (`PLE`, `MTP`, encoders) |

Reusing a block reuses its **computation structure**: weights and state are never shared implicitly — shared ownership is always declared explicitly.

### Example: `GatedMLP` standalone and inside `MoE`

```text
input ──► Linear(gate) ──► Activation ──┐
                                        × ──► Linear(down) ──► output
input ──► Linear(up)   ─────────────────┘
```

The same block acts as a standalone dense FFN or as a single expert inside `MoE`: the router selects `top-k` experts, feeds inputs, and combines outputs externally without modifying `GatedMLP`.

### Example: hybrid architecture (`GDN` + `QSA`)

```text
gdn_layer = Layer(
    mixer = GDN(...),
    ffn   = MoE(router, experts = GatedMLP(...)),
    connections = HyperConnections(...)
)

qsa_layer = Layer(
    mixer = Attention(projections, position_transform, QSASelection(...), core),
    ffn   = MoE(router, experts = GatedMLP(...)),
    connections = HyperConnections(...)
)

layers = Repeat([gdn_layer, gdn_layer, gdn_layer, qsa_layer], count)
```

This illustrates composition (not the final C API). Shared blocks contain no `if (family == GEMMA4)` branches: all differences live in explicit operations, parameters, and resource bindings.

### Attention decomposition and state storage

Attention descriptions separate five independent concerns:
1. **Input acquisition (`Q`, `K`, `V`)** (projections, stored buffer reads, or deriving one input from another).
2. **Positional transform** (`RoPE`, partial `p-RoPE`, 3D `M-RoPE`).
3. **History selection** (full context, sliding window, sparse indexers like `QSA` or `DSA` — a single `sparse` flag is insufficient; indexer cost is modeled explicitly).
4. **Attention core** (scaling, masks, `softcap`, learned sinks).
5. **State storage** (see [K/V roles in Velri-lib](../../velri-lib/docs/EN/architecture.md#3-memory-views-and-kv-roles)): separate buffers, one shared buffer, `V`-only storage with `K = RoPE(V * w_k)` derivation, or recurrent `GDN` state.

### Checklist for adding a new model
1. Document exact formulas, parameters, weights, and state updates.
2. Implement metadata parsing and checkpoint tensor-name mapping in the family adapter.
3. Assemble layers and auxiliary branches from reusable blocks (adding any missing general operation + C23 reference to `velri-lib`).
4. Verify logits and state evolution across multiple steps against an independent reference, including prefill vs. decode equivalence and zero stray allocations.

---

## 2. Target Placement JSON Configuration

Configuration is parsed once at load time via the built-in zero-dependency C23 streaming JSON scanner (`include/velri/json.h`, `src/json/json.c`), validated, and lowered into a flat placement plan (`src/config/placement.{h,c}`). Kernels never see JSON.

### Placement fields and devices
Any node in the model tree accepts three inheritable placement keys:
- **`store`** — persistent storage location (`vram:<index>` or `ram:0`; `disk` is reserved in the target schema and currently rejected as unsupported at parse time);
- **`compute`** — compute backend device for decode (and default for prefill), formatted as `<backend>:<index>`;
- **`prefill-compute`** *(optional)* — separate compute backend device for prefill (`<backend>:<index>`).

Storage locations and compute backends are kept strictly separate — compute devices use `<backend>:<index>` validated against the [backend registry](../../velri-lib/docs/EN/architecture.md#5-backend-registry-and-shared-contract) with no hardcoded backend list in the parser, while `store` accepts physical storage locations only:

| Field | Value | Meaning |
| :--- | :--- | :--- |
| `store` | `vram:0` | Device memory (VRAM) of the 0-th non-host accelerator device in context (`vram:<index>`) |
| `store` | `ram:0` | Host RAM storage (`store` only; maps to the host-memory device) |
| `store` | `disk` | Reserved for file-backed storage with explicit loading and staging buffers *(not yet implemented; rejected at parse time with `VELRI_RC_ERR_UNSUPPORTED`)* |
| `compute` / `prefill-compute` | `cpu:0` | CPU compute context |
| `compute` / `prefill-compute` | `vulkan:0` | Compute execution on the selected Vulkan device |

Device and VRAM indices bind at runtime and are reported by `velri inspect`. Passing a backend name (e.g., `vulkan:0` or `cpu:0`) to `store`, passing a storage location (`vram:N`, `ram:0`, `disk`) to `compute`/`prefill-compute`, requesting unimplemented `store: "disk"`, or using ambiguous `device:0` is never silently rewritten — the parser returns an explicit error (and unknown or disabled compute backends fail explicitly at bind time).

Pure storage/lookup scopes — **`input-layer`**, **`kv-cache`**, **`ple.table`**, and **`attention.indexer.keys`** — accept only `store` (`compute` and `prefill-compute` are rejected at parse time). Embedding lookup (`input-layer`) always runs locally on its storage device (`store=ram:0` → `cpu:0`, `store=vram:0` → `vulkan:0`) so the embedding table is never staged across devices into another backend's `scratch` buffer.

### Cascading inheritance and layer selectors
1. Only `store`, `compute`, and `prefill-compute` inherit down the model tree.
2. Under `hidden-layers`, layer selectors `"N"` and `"N-M"` (or comma-separated lists) accept the same component subtree.
3. **Precedence (highest to lowest):**
   - deepest matching node inside a matching layer selector (e.g., `hidden-layers → "32-47" → moe → routed-experts`);
   - deepest matching node directly under `hidden-layers`;
   - defaults at the `model` root.
4. Overlapping layer selectors and unknown keys are errors. Strict mode rejects out-of-range indices. In permissive mode, `inspect` flags them. The placement report includes configured component rules even when the architecture does not use those components.

During graph construction, the builder resolves placement for each storage and compute request. A separate prefill plan is prepared when the context supports multiple tokens and a compute device used by the graph differs between phases. In GPT-2 and Llama, the `kv-cache` scope places persistent state. Attention reads and writes this state on the device selected by the surrounding `attention` scope.

### Backend settings (`backends.<name>`)
Backend-specific options sit at the top level under `backends.<name>`, do not inherit through the model tree, and are validated once by the owning backend module inside `velri-lib` when creating the context.

```json
{
  "model": {
    "path": "models/qwen3.8-flash-next-00001-of-00004.vtq",
    "store": "vram:0",
    "compute": "vulkan:0",
    "hidden-layers": {
      "moe": {
        "routed-experts": {
          "store": "ram:0",
          "compute": "cpu:0",
          "prefill-compute": "vulkan:0"
        }
      }
    }
  },
  "backends": {
    "cpu": {
      "threads": 0,
      "reserve-cores": 1,
      "affinity": "auto"
    },
    "vulkan": {
      "prefill-chunk-size": 4096
    }
  }
}
```

- Apply `backends.cpu` when creating the context with `velri_ctx_create_from_json`. A fixed positive `threads` sets the pool size directly. The automatic mode (`threads: 0` or omitted) subtracts `reserve-cores` (default 1) from the accessible physical core count and clamps the result to 1–256 workers. Linux uses the calling thread’s affinity mask and SMT topology. Windows supports a single process affinity group. If the topology is unavailable, the engine uses one worker.
- `backends.cpu.variant` selects the CPU implementation when opening the context. Accepted values are `auto` (default), `base`, `avx2` and `avx512`. An explicit variant must be supported by the host CPU and the build.
- The current pool runs unpinned. `affinity: "auto"` uses this fallback, `"none"` requests it explicitly, and `"required"` returns an unsupported-configuration error. Program inspection reports the effective worker count and pinning policy alongside the JSON settings.
- Runnable dense example: [examples/serve-dense.json](../../examples/serve-dense.json); full aspirational dense and MoE target-schema examples: [examples/target-schema/example-dense.json](../../examples/target-schema/example-dense.json) and [examples/target-schema/example-moe.json](../../examples/target-schema/example-moe.json).

### Separating parsing from capability checks
Valid JSON syntax does not imply that a device supports every required op, dtype, or transfer path. Capability, transfer, and memory-budget checks run during `prepare`. Each device advertises its conformance `tier` (`T0`/`T1`/`T2`) and `supported_regions_mask` (a bit set means at least one instance of that region kind lowers natively, while `query_region` decides per instance); every backend is checked against the reference ops and region emitters by `test_conformance` (`backend_conformance`). Unknown backends, disabled-at-build backends, and missing hardware produce distinct diagnostics; `inspect` prints requested placement, resolved placement, and rule provenance.

### Vulkan KV cache and prefill precision

The top-level `"attention-mechanism"` member accepts `"auto"` (default; each backend automatically chooses its best attention kernels such as FlashAttention / cooperative FA2 prefill and Split-KV decode) or `"latent-kv"`.

For dense attention, keys and values are stored in IEEE binary16 (`F16`) by default on both CPU and Vulkan, halving KV state bytes relative to F32 while keeping attention inputs and outputs in F32. You can select this explicitly with `"kv-quantization": {"k-bits": 16, "v-bits": 16}`, or opt into full-precision F32 KV storage with `"kv-quantization": {"k-bits": 32, "v-bits": 32}`. Both prefill and decode use the selected format. On Vulkan, F16 KV requires 16-bit storage and shader arithmetic. Program preparation returns `VELRI_RC_ERR_UNSUPPORTED` for explicit 16-bit KV with latent KV and for unsupported bit-width combinations.

The independent setting `"backends": {"vulkan": {"prefill-matmul-bits": 16}}` (the default) allows large prefill linear projections to round operands to binary16 and accumulate in F32 (weights stay in their original storage). The backend uses F32 for single-token decode, small projections, and devices without the required cooperative matrix support. Set `32` to force strict F32 / compensated FP22 prefill matmul.

With F16 KV, `"backends": {"vulkan": {"prefill-attention-bits": 16}}` additionally permits dense prefill attention to round the normalized query and softmax weights to binary16 for its matrix products. Scores, softmax and the accumulated output stay in F32. On capable devices the KHR cooperative kernel handles aligned 64-, 128-, or 256-channel heads starting from 32 active query rows (while scalar FlashAttention covers 2 or more active rows across subgroup sizes 16, 32, and 64). This setting is independent of `prefill-matmul-bits`. Omitting it or choosing 32 keeps the compensated attention path on supported devices. Single-token decode keeps its existing computation.
