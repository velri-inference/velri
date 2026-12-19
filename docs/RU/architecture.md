# Архитектура и стек движка Velri

[English](../EN/architecture.md)

**Velri** отвечает за модельный и инференс-слой: загрузку чекпоинтов и весов, сборку архитектур из переиспользуемых блоков, разрешение правил размещения, токенизацию, рендер chat-шаблонов и управление сессиями и генерацией. Все вычисления, графы запуска и бэкенды устройств живут в **`velri-lib/`** ([velri-lib/docs/RU/architecture.md](../../velri-lib/docs/RU/architecture.md)).

**Текущий статус:** `VelriLib::velri` (`v0.7.0`, 20 чистых MatOps + `VELRI_OP_CUSTOM`, 15 семантических регионов, мульти-ISA C23 CPU + GLSL 460 / Vulkan 1.3 со 172 SPIR-V пайплайнами, элизией барьеров по DAG, постоянным захватом decode-графов, FlashDecoding Split-KV, потоковым `SPARSE_INDEX_TOPK`, on-the-fly `freq_mode` RoPE и общими между планами аренами WEIGHT/STATE), потоковый C23 JSON и каскадное размещение (`src/json/`, `src/config/`), внутренние переиспользуемые блоки движка (`src/blocks/`), авто-обнаруживаемые плагины форматов весов (`src/formats/exl3/`), спецификационный C23-токенизатор (`src/tokenizer/`), 4-уровневые гибридные слои и архитектуры (`src/models/`: `gpt2`, `llama`, `gemma`, `qwen4`), публичный C23-рантайм (`include/velri/velri.h`, `src/runtime/`) и UNIX CLI / OpenAI HTTP+SSE сервер (`apps/`) реализованы и проверены 21 тестовым набором CTest и `tools/check_architecture.py`.

---

## 1. Путь запроса от модели к выходу

```mermaid
flowchart TD
    Files["Файлы / директория модели + JSON-конфиг"] --> Model["Model: веса, топология и токенизатор"]
    Model --> Blocks["Блоки движка (Attention/QSA, GDN, MLP/MoE, HC, PLE)"]
    Blocks -->|"velri-lib C23 API"| Graph["Граф операций и регионов velri-lib"]
    Graph --> Prepare["Подготовка: AOT-кернелы, план памяти, упаковка весов"]
    Devices["Конфиг устройств и лимиты"] --> Prepare
    Prepare --> Program["Program: раздельные планы decode/prefill (общие веса + state)"]
    Program --> Step["Шаг Session / BatchEngine (токены + состояние последовательности)"]
    Step --> Backends["Бэкенды velri-lib: CPU / Vulkan / будущие"]
    Backends --> Out["Логиты / сэмплированные токены + обновлённое состояние"]
```

1. **Загрузка (`Model`):** автоопределение плагина формата (`src/formats/<name>/`), разбор метаданных и соседних `config.json`/`tokenizer.json`/`chat_template.jinja`, валидация хранилища весов и отображение имён тензоров на канонические имена HuggingFace.
2. **Описание вычислений:** декларативная архитектура (`src/models/arch/`) собирает модель из переиспользуемых слоёв (`src/models/layers/`) и бэкенд-независимых блоков (`src/blocks/`), формируя граф чистых MatOps, семантических регионов и явных обращений к состоянию в `velri-lib`.
3. **Подготовка (`Program`):** по JSON-размещению, лимитам (`max_ctx`, `prefill_chunk_size`, `kv-quantization`) и доступным устройствам `velri-lib` проверяет поддержку операций/регионов, подбирает AOT-кернелы, упаковывает веса, строит план памяти/передач и собирает раздельные планы decode (`max_t=1`) и prefill (`max_t=chunk`), разделяющие веса и состояние без дублирования.
4. **Исполнение (`Session` / `BatchEngine`):** каждая сессия владеет своим мутабельным состоянием (KV/GDN/conv/indexer) и слотами исполнения; один `Model` и один `Program` разделяются между множеством сессий при `0 B` аллокаций на горячем пути.

### Строгая иерархия слоёв и структура каталогов

Все границы слоёв автоматически проверяются скриптом `tools/check_architecture.py` в CTest:

| Каталог | Ответственность и границы |
| :--- | :--- |
| `apps/` (`apps/cli/`, `apps/oai/`) | UNIX CLI (`velri inspect`, `velri serve`) и OpenAI-совместимый HTTP/1.1 + SSE сервер без внешних зависимостей (`velri_oai`: HF Jinja2, `reasoning_content`, `tool_calls`, `/tokenize`, `/detokenize`, paged-KV batching). Подключает **только** публичные `include/velri/*`. |
| `include/velri/` | Публичный C23 API движка (`velri.h`, `json.h`): `Context`, `Model`, `Program`, `Session`, `BatchEngine`, `Cancel`, `Tokenizer`, `Config`. |
| `src/blocks/` | Внутренние блоки движка (`blocks.h`, не в публичном API), на 100% независимые от моделей и бэкендов (`norm`, `embedding`, `attention`/QSA, `gdn`, `mlp`/MoE, `hyper_conn`, `ple`, `lm_head`, `pre_norm`), именованный `velri_manifest`, `velri_model_builder`, расчёт KV-кэша и хуки форматов поверх `velri_lib/*`. |
| `src/models/` | Декларативные архитектуры (`arch/{gpt2,llama,gemma,qwen4}.c`), переиспользуемые гибридные слои (`layers/{gdn_layer,qsa_layer}.c`) и утилиты метаданных (`layers.{h,c}`, генерация частот on-the-fly RoPE). |
| `src/config/`, `src/json/` | Потоковый RFC 8259 JSON-сканер без зависимостей (`json.c`) и каскадный резолвер размещения (`placement_resolve.c`, `config_parse.c`, `inspect.c`). |
| `src/formats/` | Авто-обнаруживаемые плагины форматов весов (`src/formats/<name>/`, встроенный `exl3/`). Тестовые форматы живут в `tests/formats/` и никогда не линкуются в `velri_engine`. |
| `src/tokenizer/` | Чистый C23-токенизатор по спецификации (`BPE`, Viterbi `Unigram`, `WordPiece`, `WordLevel`; `formats/{hf,sentencepiece,tiktoken}.c`; вендорные Oniguruma + utf8proc; `velri_tokenize` с зонами доверия). |
| `src/runtime/` | Рантайм раздельных планов без дублирования (`context`, `model`, `program`, `session`, `batch`, `weights`, `sampler`). |
| `velri-lib/` | Автономная C23-библиотека вычислений (`VelriLib::velri`, `v0.7.0`): граф + 20 MatOps + 15 регионов + планировщик + симметричные Lego-бэкенды (`cpu`, `vulkan`), ноль модельных понятий ([подробнее](../../velri-lib/docs/RU/architecture.md)). |

Общие блоки не ветвятся по именам семейств моделей и не содержат бэкенд-специфичного кода. В контексте `velri-lib` существует единый пул рабочих потоков CPU (`velri_pool`).

### Контракт плагинов форматов весов (`src/formats/<name>/`)

Добавление нового формата контейнера весов (например, GGUF) сводится к созданию **одного самодостаточного каталога** `src/formats/<name>/` без правок в остальном движке:

1. **Авто-обнаружение CMake:** CMake сканирует `src/formats/*/` в `velri_engine` (а тестовые `tests/formats/*/` — в отдельную `velri_test_formats`), генерирует `formats.h` с регистрацией `velri_format_<name>_vtable()`, подключает опциональные `format.cmake` (сборка своих кернелов/шейдеров) и `tests.cmake`, исключая `test_*.c` из библиотеки.
2. **Канонические имена тензоров HuggingFace:** архитектуры (`src/models/arch/`) используют исключительно канонические имена HuggingFace (`model.layers.N.self_attn.q_proj.weight` и т.д.). Каждый формат транслирует нативные имена внутри себя.
3. **Типизированные метаданные и токенизатор:** формат заполняет `velri_model_desc` в `read_desc` и передаёт данные токенизатора через `velri_format_metadata.tokenizer_source` или соседние файлы HF.
4. **Обязательный pure-MatOp fallback для `VELRI_OP_CUSTOM`:** квантизованный формат проверяет наличие провайдера (`velri_format_device_supports_graph`) и ОБЯЗАН предоставить fallback на чистые MatOps (`LINEAR`/`GATHER`/`FWHT` с деквантизацией через `materialize_weight`), если у устройства нет провайдера.
5. **Встроенный плагин EXL3 (`src/formats/exl3/`):** читает одно- и многошардовые директории HuggingFace `.safetensors` EXL3 (`model.safetensors.index.json`, `config.json`, `tokenizer.json`, `chat_template.jinja`) с треллис-квантизацией `2–8 bpw` (`H256` Hadamard + эталон `exl3_ref.c`), **24** GLSL 460 SPIR-V Vulkan CoopMat/decode-шейдерами (`exl3_linear.comp`, `exl3_moe.comp`, `exl3_gated.comp`), мульти-ISA C23 CPU-кернелами (`base`/`avx2`/`avx512`/`avx512vnni`), упакованным MoE, слитым gated linear, квантизованным `embed_tokens` и построчным чтением `store: "disk"` (`exl3_embeddings.c` + `velri-lib/src/platform/rows.c`).
6. **Дисковые таблицы:** `disk_query_table` возвращает размеры и при подготовке — путь, диапазон, необязательные функции адресации и распаковки строки на месте. При `inspect` описание физического чтения не запрашивается. Программа владеет одним читателем для всех таблиц; `velri-lib/src/platform/rows.c` открывает файлы, распределяет запросы и ждёт завершения всех частей при ошибке. Вызовы из сессии и batch используют один контракт. Отрицательные, отсутствующие и выходящие за пределы таблицы ID дают нулевую строку; короткое чтение — ошибка I/O. `disk.io-threads` ограничивает пул произвольного чтения (по умолчанию 8, максимум 16 с вызывающим потоком; 1 отключает пул). Первое пакетное чтение пробует доступный параллелизм. Затем число читателей зависит от времени обработки строки этой таблицы в предыдущем успешном запросе и средней задержки пробуждения пула. Одна строка читается вызывающим потоком. Это отдельная задача от `disk.prefetch-mib` для mmap при загрузке весов. Строки весов требуют прямого чтения (`O_DIRECT` на Linux, `FILE_FLAG_NO_BUFFERING` на Windows). Нет перехода на буферизованный доступ при отказе. На программу резервируется одна выровненная страница на каждого настроенного читателя, включая вызывающий поток (32 КиБ при 8 × 4 КиБ). Этот объём входит в `ram_staging_bytes` программы и batch, в том числе при dry-run. Сессии делят один пул: запросы к нему сериализованы, независимые строки внутри запроса читаются параллельно. Метаданные и загрузка весов с размещением RAM/VRAM не подпадают под этот режим.

Потоковые входы. `velri_graph_stream_input` отмечает вход до подготовки плана; `velri_slot_bind_rows` привязывает заимствованные таблицу и ID к буферу слота. Velri-lib резервирует выровненные буферы отдельно от DMA в `ram_staging_bytes`. При одном срочном ряде вызывающий поток читает его, а пул может одновременно готовить поздние входы. При отсутствии срочных рядов возможна полностью фоновая подача. Один барьер перед первым потребителем поздних данных; для первой операции-передачи данные готовятся заранее. При массовом срочном вводе или без свободных читателей пакет выполняется синхронно. При ошибке и отмене исполнитель дожидается пула до возврата.

---

## 2. Сборка и интеграция `velri-lib`

Движок и `velri-lib/` живут в одном Git-репозитории и собираются вместе без сабмодулей и загрузок из сети. При этом `velri-lib/` остаётся самостоятельным CMake-проектом.

```sh
# Совместная сборка Velri + velri-lib и прогон всех тестов (21 цель CTest)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DVELRI_BACKENDS="cpu;vulkan"
cmake --build build -j
ctest --test-dir build --output-on-failure

# Автономная сборка библиотеки
cmake -S velri-lib -B build-lib -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build build-lib -j
ctest --test-dir build-lib --output-on-failure
```

Проверка границы потребления через установленный пакет `VelriLib 0.7.0 EXACT`:

```sh
cmake --install build/velri-lib --prefix /tmp/velri-lib-install
cmake -S . -B build-pkg -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVELRI_LIB_SOURCE_DIR= -DCMAKE_PREFIX_PATH=/tmp/velri-lib-install
cmake --build build-pkg && ctest --test-dir build-pkg --output-on-failure
```

---

## 3. Языки, инструменты и зависимости

- **Строгий C23** (`-std=c23 -Wall -Wextra -Wpedantic -Werror -fno-fast-math`) в публичных заголовках, движке, приложениях, бэкендах и переносимых мульти-ISA CPU-кернелах.
- **GLSL 460 → SPIR-V 1.6** — вычислительные шейдеры Vulkan 1.3, компилируемые AOT на хосте сборки через `glslc` (shaderc) или `glslangValidator` (`glslang-tools`) и проверяемые `spirv-val --target-env vulkan1.3`.
- **Ноль runtime-зависимостей на компиляторы, Python, PyTorch, CUDA или Rust.** Все `.spv`-бинарники встроены как C-массивы на этапе сборки.

| Задача | Инструмент / библиотека | Статус | Где используется |
| :--- | :--- | :--- | :--- |
| Компиляция шейдеров Vulkan | `glslc` (shaderc) или `glslangValidator` (glslang) | Активно (только на сборке) | AOT `.comp`/`.glsl` → SPIR-V 1.6 при наличии `vulkan` в `VELRI_BACKENDS` |
| Валидация SPIR-V | `spirv-val` (SPIRV-Tools) | Активно (сборка / CI) | Проверка каждого `.spv` под `--target-env vulkan1.3` |
| Заголовки Vulkan | Vulkan-Headers | Активно (только Vulkan) | Динамическая загрузка в `velri-lib/src/platform/` (`libvulkan.so.1` / `vulkan-1.dll`) |
| Разбор JSON | Встроенный C23-сканер без зависимостей (`include/velri/json.h`, `src/json/json.c`) | Активно | Конфиги, метаданные моделей, OAI HTTP-запросы (`0 B` аллокаций в куче) |
| Юникод и regex токенизатора | Вендорные чистые C [utf8proc v2.10.0](https://github.com/JuliaStrings/utf8proc) (MIT) + урезанный UTF-8 [Oniguruma v6.9.10](https://github.com/kkos/oniguruma) (BSD-2-Clause) | Активно | Встроены в `src/tokenizer/` (офлайн, без внешних библиотек) |
| HTTP/1.1 + SSE + Jinja2 | Встроенный C23 без зависимостей (`apps/oai/`) | Активно | OpenAI-совместимый сервер и HF-совместимый движок Jinja2 |
| Тесты и проверки | CTest (`21` цель) + `tools/check_architecture.py` | Активно | Архитектурные границы, конформность бэкендов, паритет, санитайзеры и фаззинг |

CPU-сборка (`-DVELRI_BACKENDS="cpu"`) требует только CMake, Ninja и Clang 18+ или GCC 14+ — без Vulkan SDK и шейдерного компилятора.
