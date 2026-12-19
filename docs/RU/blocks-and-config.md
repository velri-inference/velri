# Блоки моделей и конфигурация размещения

[English](../EN/blocks-and-config.md)

Документ описывает две связанные части слоя движка Velri: сборку архитектур моделей из переиспользуемых блоков поверх операций `velri-lib` и управление размещением по устройствам и настройками рантайма через JSON-конфигурацию.

Примеры конфигураций находятся в [examples/serve-dense.json](../../examples/serve-dense.json) и [examples/target-schema/](../../examples/target-schema/). Неизвестные ключи и неподдерживаемые опции отклоняются явно на этапе разбора или подготовки.

---

## 1. Уровни композиции моделей

| Уровень | Примеры | Что задаётся |
| :--- | :--- | :--- |
| **Операции, билдер и семантические регионы** (`velri-lib`, `graph.h` / `builder.h`) | `velri_builder`, **20 чистых MatOps** + `VELRI_OP_CUSTOM` и **15 эмиттеров семантических регионов** (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`, `STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM`, `SPARSE_INDEX_TOPK`) | Математика, числовые `logical_id` хранилищ, формы и типы, явные чтения/записи состояния и канонические иерархические фузируемые подграфы |
| **Переиспользуемые блоки движка** (`Velri`, `src/blocks/blocks.h`) | `velri_model_builder`, `velri_manifest`, хуки форматов, расчёт KV-кэша, `norm`, `linear`, `embedding`, `attention` (dense / sliding / latent / QSA sparse), `gdn`, `mlp` (dense / MoE), `hyper_conn`, `ple`, `lm_head`, `pre_norm` | Внутренние, на 100% независимые от моделей и бэкендов подграфы из публичных MatOps + регионов `velri-lib` |
| **Хелперы слоёв движка** (`Velri`, `src/models/layers.{h,c}`, `src/models/layers/{gdn_layer,qsa_layer}.c`) | `velri_model_params`, `velri_fill_rope_freqs_ex`, `velri_gdn_layer`, `velri_qsa_layer`, области размещения | Привязка метаданных модели, частот on-the-fly RoPE и JSON-областей к блокам движка |
| **Декларативные архитектуры** (`Velri`, `src/models/arch/`) | `gpt2.c`, `llama.c` (Llama 2/3, Mistral, Qwen2/2.5/3), `gemma.c` (Gemma 2/3), `qwen4.c` (Qwen4 dense и `Qwen4-MoE`) | Расписание слоёв, каноническое отображение весов HF, вспомогательные ветки (`PLE`, `HC`, `QSA`, `GDN`) |

Повторное использование блока переиспользует его **вычислительную структуру**: веса и состояние никогда не разделяются неявно. Общие блоки не содержат ветвлений по семействам моделей и имён бэкендов.

### Пример: `GatedMLP` отдельно и внутри `MoE`

```text
вход ──► Linear(gate) ──► Activation ──┐
                                       × ──► Linear(down) ──► выход
вход ──► Linear(up)   ─────────────────┘
```

Один и тот же блок работает как плотный FFN или как роутируемые/общий эксперты внутри `MoE`.

### Пример: гибридная архитектура `Qwen4-MoE` (`GDN` + `QSA` + `MoE` + `HC` + `PLE`)

```text
gdn_layer = GDNLayer(mixer = GatedDeltaNet(...), ffn = MoE(router, routed + shared), hc = HyperConnections(4))
qsa_layer = QSALayer(mixer = Attention(QSA streaming Top-K indexer + sparse SDPA), ffn = MoE(...), hc = HyperConnections(4))
layers    = Repeat([gdn_layer, gdn_layer, gdn_layer, qsa_layer], 10)  # 40 слоёв + дисковый PLE
```

### Декомпозиция Attention и хранение состояния

Механизм внимания разделяет пять независимых аспектов:
1. **Получение `Q`, `K`, `V`** — плотные/квантизованные проекции, общие буферы или производные ключи.
2. **Позиционное преобразование** — `RoPE` / частичный `p-RoPE` (`HALF` или `INTERLEAVED`), автоматически исполняемый на лету (`freq_mode = true`, точное 12-битное разложение без зависимости от аппаратного FMA — `528 B` вместо `512 MiB` на контексте `1M`) для всех моделей с авто-генерируемым RoPE.
3. **Выбор истории** — полный каузальный контекст, кольцевое скользящее окно или **потоковый разреженный индексатор QSA** (`VELRI_REGION_SPARSE_INDEX_TOPK`, память `O(1)` вместо `O(chunk × max_blocks)`).
4. **Ядро внимания** — масштабирование, маски, `softcap`, GQA/MQA, FlashAttention-2 prefill, Split-KV decode.
5. **Хранилище состояния** — раздельные K/V, latent KV, сжатый F16 `idx_k_pool` или фиксированные рекуррентные состояния `GDN`/conv.

---

## 2. JSON-конфигурация размещения и рантайма

Конфигурация разбирается один раз при загрузке через `include/velri/json.h` и преобразуется в плоский план размещения (`src/config/placement_resolve.c`). Кернелы никогда не видят JSON.

### Поля размещения и хранилища

Любой узел дерева `model` принимает три наследуемых ключа:
- **`store`** — постоянное расположение памяти:
  - `vram:<index>` — видеопамять N-го не-хостового ускорителя (`vram:0`, …)
  - `ram:0` — оперативная память хоста (прямое zero-copy чтение Vulkan-шейдерами по UVA/ReBAR для KV-кэша и `idx_k_pool`!)
  - `disk` — прямое чтение строк без файлового кеша ОС (обязательная поддержка прямого I/O, ограниченный буфер в RAM), поддерживается для гигантских таблиц (`input-layer` и `ple.table`)
- **`compute`** — вычислительное устройство для decode (и по умолчанию для prefill) в формате `<backend>:<index>` (`cpu:0`, `vulkan:0`, …).
- **`prefill-compute`** *(опционально)* — отдельное вычислительное устройство для prefill (`<backend>:<index>`).

Чистые области хранения — **`input-layer`**, **`kv-cache`**, **`ple.table`** и **`attention.indexer.keys`** — принимают только `store`.

### Каскадное наследование и особые правила

1. `store`, `compute` и `prefill-compute` наследуются вниз по дереву `model`.
2. Под `hidden-layers` селекторы слоёв (`"N"`, `"N-M"` или списки через запятую) принимают ту же иерархию компонентов.
3. **Приоритет (от высшего к низшему):**
   - самый глубокий узел внутри подходящего селектора слоёв (например, `hidden-layers → "37-39" → moe → routed-experts`);
   - самый глубокий узел непосредственно под `hidden-layers`;
   - значения по умолчанию в корне `model`.
4. **Наследование `indexer.keys` → `kv-cache`:** в слоях `QSA` крошечный `idx_conv_state` (`~1.5 KiB`) остаётся в области `indexer` (VRAM), а зависящий от длины контекста `idx_k_pool` относится к `attention.indexer.keys`. Если ни `indexer.keys`, ни `indexer` не задают явный `store`, **`indexer.keys` автоматически наследует `attention.kv-cache.store`** перед откатом к `attention`/`hidden-layers`/`model` — поэтому перенос `kv-cache` в `ram:0` автоматически уносит `idx_k_pool` в RAM (экономия `640 MiB`–`1.25 GiB` VRAM на контексте `1M`)!

### Пример: `Qwen4-35B-A3B` EXL3 на контексте `1M` на GPU с 16 ГБ VRAM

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

### Значения по умолчанию и точность

- **Контекст и чанк prefill (`context`):**
  - `"context": {"size": N}` задаёт `max_ctx` (0 или опущено → `max_position_embeddings` модели).
  - `"context": {"prefill-chunk-size": N}` (или `backends.vulkan.prefill-chunk-size`) по умолчанию равен **`min(max_ctx, 512)`**, обеспечивая высокое насыщение GPU CoopMat при компактном scratch (`~64 MiB` на Qwen4-35B).
- **Точность KV-кэша и индексатора (`kv-quantization`):**
  - По умолчанию используется **F16 (`"k-bits": 16, "v-bits": 16`)** — вдвое уменьшает объём KV-кэша и `idx_k_pool` относительно F32 при сохранении F32 на входах/выходах внимания.
  - Для полной точности F32 укажите `{"k-bits": 32, "v-bits": 32}`.
- **Механизм внимания (`attention-mechanism`):** `"auto"` (по умолчанию: FlashAttention / CoopMat FA2 / Split-KV / разреженный QSA) или `"latent-kv"`.
- **Настройки бэкендов (`backends.<name>`):**
  - `backends.cpu`: `threads` (`0` = авто по физическим ядрам минус `reserve-cores`), `reserve-cores` (по умолчанию `1`), `variant` (`auto`/`base`/`avx2`/`avx512`), `affinity` (`auto`/`none`/`required`).
  - `backends.vulkan`: `prefill-matmul-bits` (`16` по умолчанию для CoopMat F16 prefill matmul с накоплением в F32; `32` для строгого F32), `prefill-attention-bits` (`32` по умолчанию — компенсированный FA2; `16` — некомпенсированный F16 FA2 с F16 KV).
- **Сервер и chat-шаблон (`server`, `chat-template`):** `host`, `port`, `max-concurrent-requests`, `model-id`, `chat-template.name`/`override` и параметры по умолчанию `chat-template.kwargs` (например, `{"enable_thinking": true}`).
