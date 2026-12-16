# Публичный C API, CLI и OpenAI HTTP/SSE сервер

[English](../EN/api.md)

Документ описывает публичный **C23 API движка** (`include/velri/`) и автономные приложения поверх него (`apps/cli/`, `apps/oai/`). Внутренние вычисления, бэкенды и графы относятся к `velri-lib` ([velri-lib/docs/RU/architecture.md](../../velri-lib/docs/RU/architecture.md)).

---

## 1. Основные объекты C API (`include/velri/velri.h`)

Приложения могут линковать `velri_engine` напрямую без CLI и HTTP-сервера. Долгоживущие объекты представлены непрозрачными C-хэндлами с парными create/destroy и проверками `BUSY` (родитель не может быть уничтожен раньше потомков):

| Объект | Ответственность и время жизни |
| :--- | :--- |
| `velri_ctx` | Владеет контекстом устройств `velri-lib`, пулом потоков CPU и потокобезопасной диагностикой `velri_ctx_last_error`. Живёт дольше всех зависимых объектов. |
| `velri_model` | Хранит дескриптор модели (`velri_model_desc`), контейнер/привязки весов и метаданные токенизатора. Разделяется между программами и сессиями. |
| `velri_program` | Неизменяемый проверенный план исполнения (раздельные планы decode `max_t=1` и prefill `max_t=chunk` с общими весами и состоянием), отчёт памяти (`velri_program_memory_report`) и dry-run `inspect`. |
| `velri_session` | Мутабельное состояние последовательности (KV/GDN/conv/indexer), слоты исполнения (`0 B` аллокаций на горячем пути), zero-alloc сэмплер и переиспользование префикса за O(delta) (`velri_session_common_prefix` / `velri_session_rewind_to`). |
| `velri_batch_engine` | Общий пул страничного KV-кэша с O(1) LRU-кэшированием префиксных блоков, zero-copy дедупликацией между запросами и ragged continuous batching (`velri_batch_seq_alloc` / `velri_batch_step`). |
| `velri_tokenizer` | Чистый C23-токенизатор (`velri_tokenizer_load_from_file`, `velri_tokenizer_load_from_model`, `velri_tokenize` с недоверенными спанами `velri_byte_range` против инъекций спецтокенов, потоковый `velri_tokenizer_decode_piece`). |
| `velri_cancel` | Lock-free токен отмены для безопасного прерывания длинного prefill или при обрыве HTTP-клиента. |

Публичные заголовки никогда не экспортируют `VkBuffer`, SIMD-интринсики или сторонние типы. Стабильный бинарный ABI в v0.x не гарантируется.

### Загрузка и подготовка моделей
- **Из файла или каталога чекпоинта:** `velri_model_load_file(ctx, path, &model)` автоматически определяет плагин формата (`src/formats/exl3/` принимает как директорию многошардового чекпоинта, так и одиночный `.safetensors`).
- **Синтетические / ручные веса:** `velri_model_create_synthetic` + `velri_model_bind_weight` по каноническим именам HuggingFace (`VELRI_TYPE_F32`, `F16`, `BF16`, `W8A8` с `.weight` + `.weight_scale`).
- **Контекст и размещение:** `velri_ctx_create_from_json` настраивает `backends.<name>`; `velri_program_prepare` проверяет размещение, рассчитывает план памяти, поддерживает `dry_run = true` (0 байт аллокаций на устройствах и 0 чтений весов) и отдаёт прогресс через `velri_prepare_progress_fn`.

---

## 2. Владение буферами, синхронность и отмена

- **Синхронный `step`:** `velri_session_step` синхронен для вызывающего (внутри бэкенды `velri-lib` работают асинхронно); входные буферы должны жить до возврата, а заимствованный указатель логитов действителен до следующего мутирующего вызова сессии.
- **Ноль аллокаций на горячем пути:** `res.last_step_allocs == 0` на каждом шаге prefill и decode.
- **Ошибки и отмена:** все функции возвращают коды `velri_rc` без `abort`/`exit`/`longjmp`. При отмене уже принятой работы GPU все активные команды корректно дожидаются завершения до освобождения буферов; при возможном изменении состояния требуется `velri_session_reset`.

---

## 3. Токенизаторы и HF-совместимые Chat-шаблоны

- **Токенизатор (`src/tokenizer/`):** реализует все 4 модели HF (`BPE`, Viterbi `Unigram`, `WordPiece`, `WordLevel`), 13 нормализаторов, 11 пре-токенизаторов, 10 декодеров и загрузчики `SentencePiece` `.model`, `tiktoken` и HF `tokenizer.json` (вендорные Oniguruma + utf8proc; 0 расхождений с HF `tokenizers` на 40 токенизаторах).
- **Защита от инъекций спецтокенов (`velri_tokenize`):** шаблоны формируют буфер с зонами доверия (`oai_tbuf`), помечая разметку шаблона как `trusted`, а текст пользователя/инструментов — как `untrusted`. Управляющие спецтокены (`<|im_end|>`, `<think>`, `<tool_call>` и др.) распознаются только в доверенных спанах.
- **Движок Jinja2 (`apps/oai/oai_jinja.c`):** полноценный HF `apply_chat_template`-совместимый интерпретатор Jinja2 (`trim_blocks=True`, `lstrip_blocks=True`, `loopcontrols`, макросы/call, `tojson`, `strftime_now`, `raise_exception`, защита стека и глубины рекурсии), проверенный побайтово против Python `jinja2` на 9 реальных HF-шаблонах (`Qwen2.5`, `Qwen3`, `Qwen4`, `Llama 3.1/3.2`, `Mistral`, `Gemma 3`, `DeepSeek-R1`, `Phi-4`, `ChatML`).

---

## 4. UNIX CLI (`velri`) и OpenAI HTTP/SSE сервер (`velri_oai`)

### Команды CLI (`apps/cli/`)
```sh
./build/velri inspect                          # список обнаруженных устройств (или --json)
./build/velri inspect -c config.json [--json]  # dry-run план размещения, топология и память
./build/velri serve -c config.json [--port N]  # запуск OpenAI-совместимого HTTP/1.1 + SSE сервера
```
Поддерживает `-c -` для чтения конфига из stdin, строгое разделение `stdout`/`stderr`, прогресс-бар загрузки весов, разбивку таймингов загрузки, панель железа и логи Prefill/Decode/TTFT по каждому запросу.

### Эндпоинты OpenAI-сервера (`apps/oai/`)

| Эндпоинт | Метод | Возможности |
| :--- | :---: | :--- |
| `/v1/chat/completions` | `POST` | Полная схема чата OpenAI: все 5 ролей (`system`/`developer`/`user`/`assistant`/`tool`), составной контент, `tools`, `tool_choice`, `messages[].tool_calls`, `messages[].tool_call_id`, `messages[].reasoning_content`, `chat_template_kwargs`, `reasoning_effort`, потоковый SSE (`stream: true`, `stream_options.include_usage`), стоп-последовательности, детерминированный `seed`, переиспользование KV-префиксов (`prompt_tokens_details.cached_tokens`) и paged-KV continuous batching (`max-concurrent-requests > 1`). |
| `/v1/completions` | `POST` | Генерация по сырому промпту (sync и SSE), стоп-последовательности, сэмплинг, KV-префиксы. |
| `/v1/models` | `GET` | Список загруженной модели и метаданных. |
| `/tokenize` | `POST` | Токенизация UTF-8 с опциями `add_special`, `parse_special`, `with_pieces`. |
| `/detokenize` | `POST` | Декодирование ID токенов с опцией `skip_special_tokens`. |
| `/health` | `GET` | Проверка готовности (`200 OK`). |

### Размышления (`reasoning_content`) и вызов инструментов (`tool_calls`)

- **Thinking / Reasoning (`<think>...</think>`):**
  - Автоматически отслеживает как открытый шаблоном `<think>` (например, Qwen3/Qwen4 с `enable_thinking: true`), так и сгенерированный моделью `<think>...</think>` — поддерживая и `special: true` токены, и обычный BPE-текст.
  - Направляет текст размышлений в `message.reasoning_content` (sync) и `delta.reasoning_content` (SSE), аккуратно обрезая ведущие переводы строк после `</think>` перед основным `content`.
- **Вызовы инструментов (`<tool_call>...</tool_call>`):**
  - Включается на `/v1/chat/completions`, когда передан массив `tools` и `tool_choice != "none"` (только вне блока `<think>`; без `tools` теги `<tool_call>` остаются обычным текстом).
  - Разбирает оба распространённых формата: **стандартный JSON** (`{"name": "...", "arguments": {...}}` или строка JSON, как в Qwen2.5/Qwen3/Hermes) и **XML Qwen4 / Qwen3.5** (`<function=name><parameter=k>v</parameter></function>`, с восстановлением JSON-чисел/булевых/массивов/объектов и экранированием строк), поддерживая как `special: true`, так и текстовые теги `<tool_call>`/`</tool_call>`.
  - Отдаёт структурированный `message.tool_calls` (с `"content": null`, если текста перед вызовом не было) / SSE `delta.tool_calls` (`index`, `id`, `type: "function"`, `function: {name, arguments}`), выставляет `finish_reason: "tool_calls"`, а при битом или обрезанном по `max_tokens` блоке мягко откатывает сырой текст в `content` без потери токенов.

### Бенчмарки и профилирование (`-DVELRI_BUILD_BENCHMARKS=ON`)
- `bench_session` (`--roofline`), `bench_exl3`, `bench_cpu`, `bench_vulkan`
- `profile_session` (`-DVELRI_BUILD_PROFILER=ON`) + `tools/profile/summarize.py` для пооперационной разбивки GPU-таймстемпов Vulkan и CPU-диспатча.
