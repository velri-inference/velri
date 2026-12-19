# План работ (Roadmap)

[English](../EN/roadmap.md)

Цель проекта — проверяемый, поддерживаемый и быстрый нативный LLM-движок на C23 (без Python, PyTorch, CUDA, LLVM и шейдерных компиляторов в рантайме) поверх `velri-lib`, библиотеки композируемых чистых MatOps + семантических регионов со встроенными бэкендами **CPU + Vulkan**. Каждое изменение принимается только после проверки численной корректности, стоимости по памяти, архитектурных границ (`tools/check_architecture.py`) и измеренной скорости.

**Языки кернелов:** **C23 (CPU)** и **GLSL 460 → SPIR-V 1.6 (Vulkan)**.  
**Принцип Lego-кирпичиков:** вычислительный бэкенд — один каталог `velri-lib/src/backend/<name>/`; формат весов — один каталог `src/formats/<name>/`, без правок в остальном коде.

---

## Завершённые этапы

### Этапы 0–6 *(Завершено)* — Ядро `velri-lib`, движок с раздельными планами, токенизатор и регионы
- **Ядро и контракт бэкендов:** `Storage`/`TensorView`, роли K/V, планировщик scratch по времени жизни, UMA-отчёты памяти, разделяемые между планами арены WEIGHT/STATE, постоянный захват decode-графов Vulkan, FlashDecoding Split-KV и модульный `-DVELRI_BACKENDS` (`""`/`cpu`/`vulkan`/`cpu;vulkan`).
- **Движок и приложения:** каскадное JSON-размещение, адаптеры `GPT-2` / `Llama` / `Gemma`, публичный C23-рантайм (`Context`, `Model`, `Program`, `Session`, `BatchEngine`), переиспользование KV-префиксов (`O(delta)` rewind + `O(1)` LRU paged-KV кэш), UNIX CLI (`velri serve`, `velri inspect`) и OpenAI HTTP/SSE сервер (`apps/oai/`).
- **Чистый C23-токенизатор по спецификации (`src/tokenizer/`):** все 4 модели HF (`BPE`, Viterbi `Unigram`, `WordPiece`, `WordLevel`), 13 нормализаторов, 11 пре-токенизаторов, 10 декодеров, SentencePiece `.model`, `tiktoken` и HF `tokenizer.json` (вендорные Oniguruma + utf8proc; `0` расхождений с HF `tokenizers` на 40 токенизаторах).
- **Семантические регионы и уровни бэкендов:** иерархический lowering регионов (`T0`/`T1`/`T2`), `test_conformance` против `minimal_matops`, строгая граница `velri-lib` / движок под контролем `tools/check_architecture.py`.

### Этапы 7–10 *(Завершено)* — Чистый C23 CPU, GLSL 460 Vulkan и ≥90% аппаратного потолка
- Полный переход со Slang на **мульти-ISA C23 CPU-кернелы** (`base`/`avx2`/`avx512`, `vdpbf16ps` BF16 до `8.78 TFLOPS`, VNNI W8A8 до `18.16 TOPS`) и **AOT GLSL 460 → SPIR-V 1.6 Vulkan-шейдеры** (`vk_abi_types.h` единый ABI, XOR-swizzled F32 GEMM `25.1 TFLOPS`, CoopMat F16/BF16 `86.8 TFLOPS`, INT8 `236.5 TOPS`, `790–800 GB/s` GEMV, ≥90% STREAM/GEMM в сквозных замерах на RTX 5070 Ti и Ryzen 9 9950X).

### Этапы 11–12 *(Завершено)* — `Qwen4` (`GDN` + `QSA` + `MoE` + `HC` + `PLE`), формат EXL3 и контекст `1M`
- **20 чистых MatOps + `VELRI_OP_CUSTOM` и 15 семантических регионов:** добавлены `CONV1D`, `DELTA_RULE` (decode + чанковый WY prefill), `TOPK`, `INDEXED_LINEAR`, `AXIS_OP`, групповой `RMSNORM`, разреженные `SDPA`/`MASK`, `STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM` и потоковый `O(1)` **`VELRI_REGION_SPARSE_INDEX_TOPK`**.
- **Многошардовый плагин EXL3 safetensors (`src/formats/exl3/`):** треллис-квантизация `2–8 bpw` (`H256` Hadamard), **24** GLSL 460 SPIR-V Vulkan CoopMat/decode-шейдера, мульти-ISA C23 CPU-кернелы (`base`/`avx2`/`avx512`/`avx512vnni`), упакованный MoE, слитый gated linear, квантизованный кольцевой `embed_tokens`, построчное чтение **`store: "disk"`** (`exl3_embeddings.c` + `velri-lib/src/platform/rows.c`) и обязательный pure-MatOp fallback.
- **Оптимизация VRAM под контекст `1M` и дефолты рантайма:**
  - Потоковый `O(1)` `VELRI_REGION_SPARSE_INDEX_TOPK` (убирает scratch `O(chunk × max_blocks)`; адаптивный Split-K на decode, `0 B` scratch на prefill).
  - F16 KV-кэш по умолчанию (`16/16`) + F16 `idx_k_pool` + автоматическое наследование `indexer.keys` → `kv-cache.store` (крошечный `idx_conv_state` остаётся в VRAM).
  - On-the-fly RoPE `freq_mode` с точным 12-битным разложением без зависимости от FMA (`528 B` вместо `512 MiB` на контексте `1M`, точность `< 3e-5` на CPU, RTX 5070 Ti и `llvmpipe` при `pos = 1,048,500`).
  - Дефолтный `prefill-chunk-size` поднят с `64` до `512`.
  - **Живой результат (`Qwen4-35B-A3B` EXL3 `3.17 bpw` при `max_ctx = 1,048,576` на RTX 5070 Ti 16 ГБ):** `13.66 GiB` по плану VRAM (`15.07 GiB` в `nvidia-smi`, свободно `871 MiB`), **`3,916 tok/s`** prefill (`p711`), **`111–134 tok/s`** decode.
- **Полная функциональность OpenAI-сервера (`apps/oai/`):**
  - Полный HF-совместимый движок Jinja2 (`oai_jinja.c`, 9 реальных HF-шаблонов = 95 побайтово точных эталонов + 105 точных совпадений ID токенов) и защита от инъекций спецтокенов через `velri_tokenize`.
  - Эндпоинты `/tokenize` и `/detokenize`.
  - Нативный парсер `<think>...</think>` → `reasoning_content` / SSE `delta.reasoning_content`.
  - Нативный парсер `<tool_call>...</tool_call>` → `tool_calls` / SSE `delta.tool_calls` + `finish_reason: "tool_calls"` (поддержка и JSON, и Qwen4 XML `<function=...><parameter=...>`, и спецтокенов, и текстовых тегов).

---

## Ближайшие этапы

### Этап 13 — Новые форматы и семейства моделей (`GGUF`, `Qwen3.5`, `Gemma 4`, …)
- Самодостаточный плагин формата **GGUF** (`src/formats/gguf/`) по существующему контракту без правок вне каталога (плотные + K-quant / IQ-кернелы с pure-MatOp fallback).
- Расширение декларативных архитектур (`src/models/arch/`) строго поверх общих `src/blocks/` и `src/models/layers/` (`Gemma 4`, `Qwen3.5`, DeepSeek/MLA), проверенных против официального PyTorch на CPU и Vulkan.

### Этап 14 — Мультимодальный ввод (изображения и аудио)
- Нативные C23 + GLSL 460 энкодеры зрения (`ViT`) и аудио (`mel` + `Conformer`) поверх MatOps `velri-lib`, доступные через `include/velri/velri.h`, CLI и `apps/oai/`.

### Этап 15 — Спекулятивное декодирование (`MTP`)
- Multi-Token Prediction (`MTP`) поверх нативных весов `mtp.*` чекпоинтов с однопроходной батчевой верификацией и точным откатом KV/GDN/conv-состояния.

### Этап 16 — Полный гибридный Continuous Batching и 3-уровневое кэширование (`VRAM → RAM → Disk`)
- Расширение `velri_batch_engine` на гибридные рекуррентные (`GDN`/conv) и разреженные (`QSA`) модели.
- Опциональный 3-уровневый KV/префиксный кэш (`vram → ram → disk`) с ограниченным асинхронным вытеснением и продвижением.

### Этап 17 — Автонастройка CLI и UX
- Zero-config `velri run <model>` / `velri serve <model>` с автоматическим опросом железа (свободная VRAM, RAM, NVMe, ядра/ISA CPU) и автоматическим подбором размещения при сохранении декларативного JSON для явных переопределений.

### Далее
- **Портируемость:** CI и замеры на железе AArch64/RISC-V, нативные сборки Windows, GPU-замеры Android NDK.
- **Опциональные бэкенды:** самодостаточные Lego-кирпичики CUDA C++ (`velri-lib/src/backend/cuda/`) или Metal при необходимости.
