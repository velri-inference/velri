# Архитектура движка Velri и стек

[English](../EN/architecture.md)

**Velri** отвечает за уровень моделей и инференса: загрузку файлов модели и весов, сборку архитектур из переиспользуемых блоков, применение правил размещения, управление сеансами и генерацией. Все вычисления, граф запуска кернелов и бэкенды устройств инкапсулированы в библиотеке **`velri-lib/`** ([velri-lib/docs/RU/architecture.md](../../velri-lib/docs/RU/architecture.md)).

**Статус:** реализованы и протестированы `VelriLib::velri` (много-ISA C23 CPU + опциональный GLSL 460 / Vulkan 1.3 с DAG-анализом барьеров, захватом командных буферов decode, FlashDecoding Split-KV и общими WEIGHT/STATE-аренами), потоковый C23 JSON и каскадное размещение (`src/json/json.c`, `src/config/placement.{h,c}`), внутренние переиспользуемые блоки и именованный построитель размещения (`src/blocks/`), плагинная система форматов весов (`src/formats/<name>/`, начиная с `.vtq` v2), чистый C23 токенизатор по спецификации (`src/tokenizer/`: `BPE`, `Unigram`, `WordPiece`, `WordLevel`, SentencePiece `.model`, `tiktoken`, HF `tokenizer.json` поверх вшитых Oniguruma + utf8proc), слой моделей (`src/models/`: GPT-2, Llama/Qwen2), публичный C23 рантайм движка (`include/velri/velri.h`, `src/runtime/`), а также UNIX-CLI и OpenAI HTTP/SSE-сервер (`apps/`). Дальнейшие семейства моделей и инструменты описаны в [roadmap.md](roadmap.md).

---

## 1. Путь запроса от модели до результата

```mermaid
flowchart TD
    Files["Файлы модели + JSON-конфиг"] --> Model["Model: описание весов и топологии"]
    Model --> Blocks["Блоки модели (MLP, Attention, MoE, GDN)"]
    Blocks -->|"C23 API velri-lib"| Graph["Граф операций velri-lib"]
    Graph --> Prepare["Подготовка: выбор AOT-кернелов, память, упаковка"]
    Devices["Конфиг устройств и лимиты"] --> Prepare
    Prepare --> Program["Program: неизменяемый план исполнения"]
    Program --> Step["Session::step (токены + состояние последовательности)"]
    Step --> Backends["Бэкенды velri-lib: CPU / Vulkan / будущие"]
    Backends --> Out["Логиты / токены + обновлённое состояние"]
```

1. **Загрузка (`Model`):** читаем конфигурацию модели, проверяем контейнер весов и сопоставляем имена тензоров.
2. **Описание вычислений:** адаптер семейства собирает модель из переиспользуемых блоков ([blocks-and-config.md](blocks-and-config.md)), добавляя операции и явные обращения к состоянию в граф `velri-lib`.
3. **Подготовка (`Program`):** с учётом JSON-размещения, лимитов (контекст, батч, память) и доступных устройств `velri-lib` проверяет поддержку операций, выбирает AOT-кернелы, упаковывает постоянные веса и строит план памяти и передач.
4. **Исполнение (`Session`):** каждый запрос держит собственную историю токенов, изменяемое состояние и рабочие слоты; одна `Model` и один `Program` разделяются между несколькими сеансами.

### Граница ответственности и каталог исходников

| Проект / каталог | Статус | Ответственность |
| :--- | :--- | :--- |
| Velri: `include/velri/` | Есть | Публичный C23 API движка (`Context`, `Model`, `Program`, `Session`, `Cancel`) |
| Velri: `src/blocks/` | Есть | Внутренние переиспользуемые блоки (`norm`, `embedding`, `attention`, `mlp`, `lm_head`, `pre_norm`), именованный `velri_manifest`, построитель размещения (`velri_model_builder`), расчёт KV-кэша и хуки форматов поверх `velri_lib/*` |
| Velri: `src/models/`, `src/config/`, `src/formats/`, `src/tokenizer/` | Есть | Автообнаруживаемые адаптеры семейств (`gpt2`, `llama`), каскадный JSON-конфиг, автообнаруживаемые плагины форматов весов (`src/formats/<name>/`), токенизатор по спецификации (`BPE`/`Unigram`/`WordPiece`/`WordLevel`, `formats/{hf,sentencepiece,tiktoken}.c`) |
| Velri: `src/runtime/` | Есть | Единый и двухплановый рантайм без дублирования памяти, сеансы, батчинг (`BatchEngine`), чанковый prefill, семплирование без аллокаций |
| Velri: `apps/` | Есть | UNIX-CLI (`apps/cli/`: `velri inspect`, `velri serve`) и встроенный OpenAI-совместимый HTTP/1.1 + SSE-сервер без зависимостей (`apps/oai/`: `velri_oai`, чат-шаблоны, paged-KV батчинг) |
| Velri: `tests/integration/` | Есть | Проверка подключения публичного C API и CMake-пакета `VelriLib` |
| `velri-lib/` | Есть | Тензоры, граф, `builder.h` + генераторы регионов (`velri_region_sdpa`), планировщик памяти, много-ISA C23 CPU-кернелы и GLSL 460 → SPIR-V 1.6 Vulkan-шейдеры, `velri_pool` ([подробнее](../../velri-lib/docs/RU/architecture.md)) |

Общие блоки не ветвятся по имени семейства модели и не содержат кода конкретных устройств (AVX-инструкций, вызовов Vulkan или пула потоков). Движок и библиотека не заводят конкурирующих пулов CPU: единый пул принадлежит контексту `velri-lib`.

### Контракт плагинов форматов весов (`src/formats/<name>/`)

Добавление нового контейнера весов (например, GGUF или safetensors) сводится к добавлению **одного самодостаточного каталога** `src/formats/<name>/` (или `tests/formats/<name>/` для тестовых форматов) без правок в остальных частях движка:

1. **Автообнаружение в CMake:** CMake сканирует `src/formats/*/` в `velri_engine` (а тестовые форматы `tests/formats/*/` — в отдельную тестовую библиотеку `velri_test_formats`, которая никогда не линкуется в `velri_engine` и приложения), генерирует `formats.h` с регистрацией `velri_format_<name>_vtable()`, подключает опциональный `format.cmake` для правил сборки кернелов/шейдеров формата (иначе собирает `*.c`, исключая `test_*.c`) и опциональный `tests.cmake`.
2. **Канонические имена тензоров HuggingFace:** архитектуры моделей (`src/models/arch/`) не зависят от формата и обращаются к весам по каноническим именам HuggingFace (`model.layers.N.self_attn.q_proj.weight` и т.д.). Каждый формат сам отображает свои нативные имена в канонические (`canonical_name`, `find_tensor`, `tensor_at`, `detect_from_tensors`; контракт описан в `src/formats/format.h`).
3. **Типизированные метаданные и источник токенизатора:** формат заполняет типизированный `velri_model_desc` в `read_desc` и может передать типизированный `velri_tokenizer_source` (записи словаря с флагами added/special/strip, явные пары слияний BPE, ID спецтокенов, режим претокенизатора/декодера, чат-шаблон) через `velri_format_metadata.tokenizer_source` без JSON. BPE требует явного списка слияний (score/ранги токенов не используются). Разбор `tokenizer.json` HuggingFace реализован как один из поставщиков `velri_tokenizer_source`.
4. **Обязательный чистый MatOp-fallback для `VELRI_OP_CUSTOM`:** квантованные форматы, испускающие операции `VELRI_OP_CUSTOM`, проверяют наличие провайдера на устройстве (`velri_format_device_supports_graph`) и ОБЯЗАНЫ предоставлять fallback на чистых MatOps (`LINEAR` / `GATHER` / `FWHT` с деквантованием на этапе загрузки/привязки через `materialize_weight`), если провайдера нет хотя бы на одном вычислительном устройстве-потребителе (единое представление каждого веса во всех планах, разделяющих веса). Отсутствие кастомного провайдера никогда не приводит к `VELRI_RC_ERR_UNSUPPORTED`. **Стоимость fallback по памяти:** каждый материализованный вес занимает плотный F32-буфер (`4 Б/элемент`, примерно в 8–16× больше сжатого VTQ) на каждый подготовленный `velri_program` и на каждое устройство хранения, плюс временный host staging-буфер размером с наибольший материализованный тензор при загрузке в VRAM; рантайм сам не вызывает `release_host_pages` после материализации — `materialize_weight` МОЖЕТ советовать ОС вытеснить собственные чистые mmap-страницы квантованного источника сразу после деквантования (`.vtq` делает это через `release_host_pages`; иначе эти страницы остаются отображёнными до закрытия модели).

---

## 2. Сборка и подключение `velri-lib`

Движок и `velri-lib/` живут в одном репозитории с общей историей Git и собираются вместе без подмодулей и без скачивания из сети. При этом `velri-lib/` сохраняет собственную точку входа CMake и может собираться и устанавливаться отдельно.

```sh
# Совместная сборка Velri + velri-lib и прогон всех тестов
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build build
ctest --test-dir build --output-on-failure

# Автономная сборка только библиотеки
cmake -S velri-lib -B build-lib -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build build-lib
ctest --test-dir build-lib --output-on-failure
```

Для проверки чистоты границы потребителя движок также можно собрать против установленного пакета `VelriLib 0.7.0 EXACT`:

```sh
cmake --install build/velri-lib --prefix /tmp/velri-lib-install
cmake -S . -B build-pkg -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVELRI_LIB_SOURCE_DIR= -DCMAKE_PREFIX_PATH=/tmp/velri-lib-install
cmake --build build-pkg && ctest --test-dir build-pkg --output-on-failure
```

---

## 3. Языки, инструменты и зависимости

### Языки и стандарты
- **C23** (`C_STANDARD=23`, `C_STANDARD_REQUIRED=ON`, `C_EXTENSIONS=OFF`) — публичные заголовки (`include/velri/`, `include/velri_lib/`), внутренний контракт бэкендов, рантайм движка, приложения, бэкенды (`LANGUAGES C`) и переносимые много-ISA CPU-кернелы (`base`/`avx2`/`avx512`, ARM64, RISC-V 64).
- **GLSL 460 → SPIR-V 1.6** — compute-шейдеры Vulkan 1.3, компилируемые AOT при сборке ([velri-lib/docs/RU/kernels.md](../../velri-lib/docs/RU/kernels.md)).
- **Сборка:** CMake 3.21+, Ninja, **Clang 18+** или **GCC 14+** (этого достаточно для CPU-сборки на **Linux** x86-64 / AArch64 / RISC-V 64 / RVV, **Windows** x86-64 / ARM64, **Android** `arm64-v8a` / `x86_64` и **macOS**); при включённом `"vulkan"` в `-DVELRI_BACKENDS` также требуются Vulkan Headers и `glslc` (shaderc) или `glslangValidator` (`glslang-tools`) + `spirv-val` (`spirv-tools`). Подробнее — в [velri-lib/docs/RU/kernels.md](../../velri-lib/docs/RU/kernels.md).

### Инструменты сборки vs зависимости рантайма

**Готовому движку при запуске не нужны компиляторы шейдеров (`glslc`/`glslang`/`shaderc`), LLVM, Python, PyTorch и Rust.** Вся компиляция GLSL 460 → `.spv` выполняется на машине сборки (AOT) и встраивается в бинарник как C-массивы.

| Задача | Инструмент / библиотека | Статус | Где используется |
| :--- | :--- | :--- | :--- |
| Компиляция шейдеров Vulkan | `glslc` ([shaderc](https://github.com/google/shaderc), Apache-2.0) или `glslangValidator` ([glslang](https://github.com/KhronosGroup/glslang)) | Активно (AOT, только Vulkan) | **Только сборка (AOT):** `.comp`/`.glsl` → SPIR-V 1.6 `.spv` при `vulkan` в `-DVELRI_BACKENDS` |
| Валидация SPIR-V | [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) (`spirv-val`, `spirv-opt`, Apache-2.0) | Активно | **Только сборка / CI:** проверка `.spv` под `--target-env vulkan1.3` |
| Объявления Vulkan | [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) (Apache-2.0/MIT) | Активно | Только при включённом Vulkan-бэкенде внутри `velri-lib` |
| Загрузка функций Vulkan | [volk](https://github.com/zeux/volk) (MIT, C) | План | Внутренний слой Vulkan в `velri-lib`; отдельные таблицы на устройство |
| Аллокатор памяти GPU | [VMA](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) (MIT, C++/C API) | План | Внутри Vulkan-бэкенда (время жизни ресурсов задаёт планировщик `velri-lib`) |
| Разбор JSON (конфиг и метаданные) | Встроенный zero-dependency C23 потоковый сканер (`include/velri/json.h`, `src/json/json.c`) | Активно | Загрузка конфига, футер `.vtq` и HTTP-запросы; 0 B аллокаций, на горячем пути JSON нет |
| Unicode и regex токенизатора | Вшитые чистые C [utf8proc v2.10.0](https://github.com/JuliaStrings/utf8proc) (MIT) + урезанная UTF-8 [Oniguruma v6.9.10](https://github.com/kkos/oniguruma) (BSD-2-Clause) в `third_party/` | Активно | Встроены в `src/tokenizer/` (офлайн-сборка, 0 внешних runtime-библиотек) |
| HTTP/1.1 + SSE-сервер | Встроенный zero-dependency C23-сервер (`apps/oai/`) | Активно | Опциональный OpenAI-совместимый сервер `/v1/chat/completions` и `/v1/completions` |
| C-тесты и фикстуры | CTest + наборы тестов C23 + Python-фаззер и сверка (`tools/fuzz_tokenizer.py`) | Активно | Автотесты, дифференциальный фаззинг токенизатора и проверка архитектурных границ |

CPU-сборка не требует Vulkan SDK; выключенные бэкенды не добавляют своих заголовков и библиотек в сборку.

### Внешние контрольные ориентиры
- **Контрольные BLAS-реализации для бенчмарков:** BLIS / OpenBLAS — только как внешний ориентир в тестах/замерах, не зависимость движка.

### Правила подключения зависимостей
- При интеграции фиксируется конкретный release/commit, контрольная сумма и лицензионные уведомления; получение зависимостей — отдельный явный шаг, после которого сборка работает **офлайн**.
- Типы сторонних библиотек не проникают в публичные заголовки `include/velri/` и `include/velri_lib/`.
- Перед интеграцией проверяется, создаёт ли библиотека собственные потоки и хранит ли глобальное состояние.
