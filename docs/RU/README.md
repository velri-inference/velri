# Документация Velri

[English](../EN/README.md)

**Velri** (`v0.2.0`) — нативный движок инференса нейросетей и LLM для Linux, Windows и Android, рассчитанный на запуск крупных плотных, гибридных и Mixture-of-Experts моделей, веса которых не помещаются целиком в VRAM, за счёт явного планирования памяти, оффлоада CPU+GPU и потокового чтения таблиц с диска (`store: "disk"`). Движок написан на **C23** с публичным C23 API, без Python, PyTorch, CUDA, LLVM и шейдерных компиляторов в рантайме. Встроенные бэкенды — **CPU** (портативные мульти-ISA C23-кернелы) и **Vulkan** (AOT-шейдеры GLSL 460 → SPIR-V 1.6).

Вычисления, графы запуска и бэкенды устройств вынесены в **`velri-lib/`** внутри репозитория. Документация разделена без дублирования: внутренности библиотеки описаны в `velri-lib/docs/RU/`, а движок, модели, сервер и замеры — здесь.

---

## Что работает сейчас

- **Движок Velri (`velri_engine`):** загружает модели через авто-обнаруживаемый контракт плагинов форматов (`src/formats/<name>/`, встроенный плагин **EXL3** для одно- и многошардовых `.safetensors` с `2–8 bpw` треллис-квантизацией, **24** Vulkan CoopMat/decode-шейдерами, мульти-ISA C23 CPU-кернелами, упакованным MoE, квантизованным `embed_tokens`, NVMe-стримингом `store: "disk"` и обязательным pure-MatOp fallback), токенизирует через чистый C23-токенизатор по спецификации (`BPE`, Viterbi `Unigram`, `WordPiece`, `WordLevel`, SentencePiece `.model`, `tiktoken`, HF `tokenizer.json` на вендорных Oniguruma + utf8proc с защитой спецтокенов по зонам доверия) и исполняет **`GPT-2`**, **`Llama` (`Llama 2/3`, `Mistral`, `Qwen2/2.5/3`)**, **`Gemma` (`Gemma 2/3`)** и **`Qwen4` (`qwen4` / `qwen4_moe` с `GDN`, `QSA`, `MoE`, `Hyper-Connections` и дисковым `PLE`)** на CPU, Vulkan и гибридных схемах с F16 KV-кэшем по умолчанию, `prefill-chunk-size = 512`, on-the-fly RoPE для контекста `1M+` и независимыми конкурентными сессиями. [Публичный API](api.md)
- **Сервер и UNIX CLI (`apps/oai/`, `apps/cli/`):** `velri_oai` — встроенный OpenAI-совместимый HTTP/1.1 + SSE сервер без внешних зависимостей (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`, полноценный HF-совместимый Jinja2-движок, `<think>` → `reasoning_content`, `<tool_call>` → `tool_calls` [JSON и Qwen4 XML], кэширование префиксов KV, continuous paged-KV batching, отмена при обрыве клиента и тайминги Prefill/Decode); `velri` предоставляет `velri serve` и `velri inspect` (текст или `--json`).
- **Вычислительная библиотека (`VelriLib::velri`, `v0.7.0`):** потребители линкуют `VelriLib::velri` и подключают `<velri_lib/velri_lib.h>` — **20 чистых MatOps** + `VELRI_OP_CUSTOM`, **15 семантических регионов**, планировщик scratch по времени жизни, мульти-ISA C23 CPU-кернелы и модульный Vulkan 1.3 GLSL 460 → SPIR-V 1.6 бэкенд (**172** пайплайна, `CoopMat`, FlashAttention-2, Split-KV, потоковый `O(1)` `SPARSE_INDEX_TOPK`, replay захваченных командных буферов и прямой UVA/ReBAR-доступ к KV в RAM). [Архитектура и сборка](architecture.md)

---

## Карта документации

### Движок Velri (`docs/RU/`)
| Документ | Содержание |
| :--- | :--- |
| [Архитектура и стек](architecture.md) | Пайплайн движка, плагины форматов, граница с `velri-lib`, сборка и зависимости |
| [Блоки и конфигурация](blocks-and-config.md) | Композиция моделей из блоков, роли K/V, дефолты F16/индексатора и JSON-схема размещения |
| [Внешний C API и сервер](api.md) | `Context`, `Model`, `Program`, `Session`, `BatchEngine`, ошибки/отмена, CLI (`serve`/`inspect`) и OpenAI HTTP/SSE сервер (`velri_oai`) |
| [Методика измерений](performance.md) | Как измеряется скорость (TFLOPS/TOPS, GB/s), ориентиры потолков и таблицы сравнений |
| [План работ](roadmap.md) | Завершённые этапы (0–12 + EXL3, OAI Jinja2/reasoning/tools, оптимизация 1M-контекста) и ближайшие цели |
| [Словарь](glossary.md) | Термины Velri, `velri-lib`, кернелов и архитектур моделей |

### Вычислительная библиотека (`velri-lib/docs/RU/`)
| Документ | Содержание |
| :--- | :--- |
| [Архитектура Velri-lib](../../velri-lib/docs/RU/architecture.md) | Трёхслойная схема, роли K/V, 20 MatOps, 15 регионов, реестр бэкендов и шина передач через RAM |
| [Сравнение ядер с GGML](ggml-kernel-audit.md) | CPU, SIMD и Vulkan: кандидаты для переноса, ограничения и критерии проверки. |
| [Кернелы: Multi-ISA C23 и GLSL 460](../../velri-lib/docs/RU/kernels.md) | Мульти-ISA C23 CPU-кернелы (`base`/`avx2`/`avx512`, BF16, VNNI), **172** GLSL 460 → SPIR-V 1.6 Vulkan-шейдера и численные контракты |
| [Исполнение и синхронизация](../../velri-lib/docs/RU/execution.md) | `prepare`, бюджеты памяти и UMA, гибрид GPU↔RAM↔CPU, UVA/ReBAR, синхронизация Vulkan и отмена |
