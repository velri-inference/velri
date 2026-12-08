# План работ (Roadmap)

[English](../EN/roadmap.md)

Цель — проверяемый, понятный и быстрый нативный движок на C23 (без Python и PyTorch в рантайме) поверх `velri-lib` — библиотеки модульных кернелов MatOps с первыми бэкендами **CPU и Vulkan**. Каждая переносимая или новая часть принимается только после проверки корректности, расхода памяти и полной стоимости выполнения.

**Языки кернелов.** Кернелы написаны на **C23 (CPU)** и **GLSL 460 → SPIR-V 1.6 (Vulkan)** (перенос с Khronos Slang завершён в декабре 2026 года на этапах 7–9). Будущий CUDA-бэкенд, если понадобится, — на CUDA C++.

**Лего-архитектура — жёсткое требование:** новый бэкенд — один каталог `velri-lib/src/backend/<name>/`, новый формат весов — один каталог `src/formats/<name>/`, без правок в остальном коде.

Этапы показывают зависимости. Каждый нетривиальный этап начинается со страницы дизайна, утверждённой владельцем проекта.

---

### Этап 0 *(выполнен, заархивирован в `archive/c23-cpu-legacy`)* — Первоначальный C23/SIMD-ориентир
Ручная C23/SIMD-база (`VelriLib::cpu` и устаревший `cpu_linear`), постоянный пул потоков `velri_pool` (pthreads), независимые FP64/INT64-эталоны и интеграция с корнем `Velri` (как подкаталог и как установленный CMake-пакет `VelriLib`). Ручная SIMD-реализация служила планкой по скорости и точности для Slang CPU и сохранена в ветке `archive/c23-cpu-legacy`.

---

### Этап 1 *(выполнен)* — Минимальное ядро `velri-lib` и контракт бэкендов
Реализовано ядро библиотеки `VelriLib::velri` ([velri-lib/docs/RU/architecture.md](../../velri-lib/docs/RU/architecture.md)):
- `Storage` / `TensorView`, явные роли K/V (`VELRI_KV_SEPARATE` / `SHARED` / `DERIVED`), центральный реестр операций, построитель графа и планировщик памяти scratch-арен по времени жизни с учётом UMA;
- C-контракт бэкенда из 6 групп (`query_operation`, `prepare_op`, `submit`, `poll`, `wait`), статическая регистрация и автоматические передачи `Device A → RAM staging → Device B`;
- модульные бэкенды (`-DVELRI_BACKENDS="cpu;vulkan"`, проверено вплоть до `""`) и управляемый бэкенд `mock_async` (`tests/core/test_core_contract.c`).

---

### Этап 2 *(выполнен)* — MatOps на Slang AOT (CPU + Vulkan)
`slangc` встроен в CMake как AOT-компилятор времени сборки ([velri-lib/docs/RU/kernels.md](../../velri-lib/docs/RU/kernels.md)): общие Slang-модули для базовых MatOps (`GEMV`/`GEMM` в `F64`/`FP32`/`FP16`/`BF16`/`W8A8`/`W8A32`, нормализации, `RoPE`, активации, `Softmax`, `FWHT`, `QuantRow`, преобразования), компиляция в SPIR-V 1.6 и CPU `.o` (`base`/`avx2`/`avx512`), запуск через `velri_pool` с `0 Б` аллокаций в горячем пути, сверка с независимыми C23-эталонами. Этапы 7–9 заменяют этот тулчейн.

---

### Этап 3 *(выполнен)* — Сквозной декодер и каркас движка (CPU + Vulkan + гибрид)
Потоковый C23 JSON и каскадное размещение (`src/json/json.c`, `src/config/`), декларативные архитектуры (`src/models/arch/`), устранение лишних барьеров DAG, постоянный захват графа декода в Vulkan, FlashDecoding Split-KV и публичный C23-рантайм (`include/velri/velri.h`: `Context`, `Model`, одно- и двухплановый `Program` без дублирования, `Session`, сэмплер без аллокаций).

**Проверено:** `prefill` и `decode` совпадают с независимыми эталонами при разбиении на чанки и по одному токену на CPU, Vulkan и в гибридном двухплановом размещении `prefill-compute != compute` без дублирования весов и KV, с `0 Б` аллокаций в горячем пути, изоляцией сессий и безопасной отменой/сбросом.

---

### Этап 4 *(выполнен)* — Реальные модели и приложения
Подключаемые форматы весов (`src/formats/<name>/`, первый — `.vtq`), токенизатор (`src/tokenizer/`), загрузка реальных весов для адаптеров GPT-2 и Llama/Qwen2, UNIX CLI (`apps/cli`) и OpenAI-совместимый HTTP/SSE-сервер (`apps/oai`) с чат-шаблонами, отменой по обрыву клиента, continuous batching (`velri_batch_engine`, paged-KV) и **переиспользованием префикса (KV Prefix Reuse)**: O(delta) откат сессии (`velri_session_common_prefix` / `velri_session_rewind_to`), O(1) LRU-кэш блоков paged-KV с zero-copy дедупликацией между параллельными запросами и отчётом `prompt_tokens_details.cached_tokens`.

---

### Этап 5 *(выполнен, декабрь 2026)* — Аудит и чистые контракты
- **Аудит:** 74 находки исправлены и проверены независимым ревью.
- **Универсальное внимание:** скалярное flash-внимание для любого размера subgroup (16/32/64) и многотокенного префилла; путь NV FA2, работавший только у одного вендора, удалён; общий `attention_prefill` оставлен запасным путём там, где он по замерам быстрее.
- **Контракт плагинов форматов:** автообнаружение форматов, канонические имена тензоров HuggingFace, типизированный источник токенизатора и запасной путь на чистых MatOps для каждого `VELRI_OP_CUSTOM`, так что любой бэкенд исполняет любой формат (доказано тестовым форматом toy).
- **Разделение `velri-lib` и движка:** в `velri-lib` остались только IR графа, MatOps, типизированный построитель графа (`velri_lib/builder.h`), канонические эмиттеры регионов (`velri_region_sdpa`), планировщик, исполнитель и бэкенды; блоки, слои, именованный манифест весов, скоупы размещения, размер KV-кэша и хуки форматов живут в движке (`src/blocks/`). Границу проверяет `tools/check_architecture.py`.

---

### Этап 6 *(выполнен, декабрь 2026)* — Слияние через семантические регионы и уровни бэкендов
Заменены распознаватели шаблонов в бэкендах (включая `try_fuse_multi_w8a8` на CPU и зависящий от порядка `velri_vk_match_fast_w8a8_decode` на Vulkan) иерархическими эмиттерами регионов в библиотеке (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`, `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`, контракт бэкендов v6 с `describe_region_weight_pack`, `packed_inputs_mask`, `dead_outputs_mask`). Бэкенд объявляет `supported_regions_mask` и уровни **T0** (чистые MatOps), **T1** (+ SDPA), **T2** (+ регионы).

**Проверено:** единый набор `test_conformance` против `minimal_matops` проходит на каждом бэкенде и уровне; `check_architecture.py`, матрица Lego-сборок (`""`/`cpu`/`vulkan`/`cpu;vulkan`) и GCC Debug + ASan/UBSan чистые; A/B-замеры против `main` без регрессий (Vulkan F32 +5.88%, W8A8 untied +0.28%, W8A8 tied +23.61%, GPT-2-XL +0.04%, CPU F32 +0.09%, CPU W8A8 +0.27%).

---

### Параллельная дорожка *(выполнена, декабрь 2026)* — Токенизатор по спецификации
Реализован полностью общий, бэкенд- и модельно-независимый C23-конвейер токенизации (`src/tokenizer/tok_{unicode,norm,pretok,fastpath,added,model_bpe,model_unigram,model_wp_wl,postproc,decoder}.c`, `src/tokenizer/formats/{hf,sentencepiece,tiktoken}.c`) поверх вшитых чистых C-зависимостей **Oniguruma v6.9.10** (урезанная UTF-8 версия, BSD-2-Clause) и **utf8proc v2.10.0** (MIT) в `third_party/`:
- Все 4 модели (`BPE`, `Unigram` с Витерби, `WordPiece`, `WordLevel`), все 13 общих нормализаторов (включая SentencePiece `Precompiled` Double-Array Trie), все 11 предтокенизаторов, `added_tokens` со всеми флагами (`special`/`single_word`/`lstrip`/`rstrip`/`normalized`), постпроцессоры (`TemplateProcessing`, `ByteLevel`) и все 10 декодеров (`decode_chain`). Исторические псевдонимы HF (`BertNormalizer`, `BertPreTokenizer`, `BertProcessing`, `RobertaProcessing`) раскрываются исключительно на границе парсера `src/tokenizer/formats/hf.c` в общие примитивы; в рантайме 0 хардкодов под модели.
- Регулярные выражения исполняются Oniguruma; ускорители (`tok_fastpath.c`) включаются только по побайтовому совпадению строки regex и проверяются на равенство с Oniguruma.
- Незнакомый компонент, опция или дубль `"type"` дают немедленную ошибку загрузки; роли спецтокенов извлекаются строго из `post_processor`, `tokenizer_config.json` и `generation_config.json`; добавлен публичный `velri_tokenizer_encode_ex`.
- Конвертеры `tiktoken` и `SentencePiece` (чистый C protobuf-парсер `.model`) транслируются в тот же общий конвейер (`src/tokenizer/formats/{tiktoken,sentencepiece}.c`), а плагины контейнеров весов (`src/formats/<name>/`) подают данные в токенизатор через его общий API (`velri_tokenizer_source` / HF JSON буферы) без привязки `src/tokenizer/` к `src/formats/`.

**Проверено:** 3 независимых ревью (финальное `PASS`), `check_architecture.py` (0 нарушений), `tokenizer_spec` (`160/160` PASS, включая сверку реальных `spiece.model`/`tokenizer.model` с `tokenizer.json`), дифференциальный фаззер `tools/fuzz_tokenizer.py` против HF `tokenizers 0.23.3` на **40 токенизаторах** (30 реальных HF + 10 синтетических на все компоненты, **80 000–160 000 проверок**, включая `fastpath ON vs OFF`) — **0 расхождений**, Clang 21 Release `-Werror` (`17/17` CPU `ctest`) и GCC 15 Debug ASan/UBSan/LSan (`17/17` `ctest` + 19 200 фазз-проверок с `0` утечек и `0` ошибок).

---

### Этап 7 *(выполнен, декабрь 2026)* — Vulkan-кернелы: Slang → GLSL
Все 123 SPIR-V пайплайна (114 прод-пайплайнов Vulkan в `velri-lib/src/backend/vulkan/kernels/*.comp`, 6 benchmark ceilings в `velri-lib/tools/vk_ceilings.comp` и 3 VTQ-пайплайна в `src/formats/vtq/kernels/vtq_trellis.comp`) перенесены на GLSL 460 (`glslc` / `glslangValidator` + `spirv-val --target-env vulkan1.3`) с единым C23/GLSL ABI-заголовком `vk_abi_types.h` (44 структуры, проверка `PushConstant <= 128 B` и `VK_SPV_SMEM_BYTES_*` прямо по бинарному `.spv`). `slangc` полностью удалён из Vulkan и VTQ.

**Проверено:** 8 независимых ревью `PASS`, Clang Release `21/21`, GCC Debug ASan/UBSan `21/21`, сборка `""`/`cpu`/`cpu;vulkan` без `slangc`, `check_architecture.py` (0 нарушений), A/B vs Slang на RTX 5070 Ti: Synth Llama F32 `-0.33%` (`max_abs_diff = 0.0`, бит-в-бит!), GPT-2-XL 1.5B `-1.34%`, GEMV `+0.18..+0.84%`, CoopMat F16 `+3.78%`, W8A8 fast decode GQA-2/4 `+0.4..+1.0%`.

---

### Этап 8 *(выполнен, декабрь 2026)* — CPU-кернелы: Slang → C
Все 59 CPU-кернелов (10 `.slang`-файлов, 3 108 строк) перенесены в 8 единых C23-исходников (`velri-lib/src/backend/cpu/kernels/{norm,rope,elementwise,batch_fusion,gather_copy,linear,batched_linear,flash_sdpa}.c` + `common.h`/`linear_shared.h`/`kernel_table.h`), компилируемых под x86-64 `base`/`avx2`/`avx512` (и AArch64) через векторные расширения `__attribute__((vector_size(...)))` и `_Float16` без `<immintrin.h>` (кроме существующего VNNI в `w8a8.c`). Общие C/GLSL константы вынесены в `velri-lib/src/math/math_constants.h`; `slangc` полностью удалён из CPU-кирпичика.

**Проверено:** `velri_kernels` на `base`/`avx2`/`avx512`, `backend_conformance`, сборка `-DVELRI_BACKENDS="cpu"` без `slangc`, Clang Release `21/21`, GCC Debug ASan/UBSan `16/16`, `check_architecture.py` (0 нарушений), 4 независимых ревью `PASS`, A/B `bench_session cpu` vs `main` в пределах шума (`base` +0.05%, `avx2` +0.53%, `avx512` -0.37%, trajectory hash `f667503c13754aaf`).

---

### Этап 9 *(выполнен, декабрь 2026)* — Чистка тулчейна и правил
Удалены все оставшиеся артефакты Slang (`velri-lib/cmake/slang_common.cmake`, `velri-lib/src/math/slang/`, `.agents/skills/slang-aot/`) и шаги `slangc` из CMake, тулчейнов и GitHub Actions CI (`cpu.yml`, `kernels.yml`, добавлен `glslang-tools` для сборок Vulkan/Android). Переименован `bench_slang_cpu` → `bench_cpu`, генерация Vulkan перенесена в `generated/vulkan`, обновлены `tools/check_architecture.py` и его юнит-тесты (чистота общей математики C23 + GLSL 460, учёт `.comp`/`.glsl` и `#include`, запрет любых `.slang`), обновлены `AGENTS.md`, скиллы и вся документация EN/RU.

**Проверено:** независимое ревью `PASS`, `check_architecture.py` (0 нарушений), `test_check_architecture.py` (22/22 PASS), 0 файлов `.slang` в дереве, полная сборка с `PATH="/usr/bin:/bin"` (без `slangc`): Clang 21 Release `-Werror` (`21/21` `ctest` + `bench_session`, `profile_session`, `bench_cpu`, `bench_vulkan`), матрица Lego (`""`/`"cpu"`/`"vulkan"`/`"cpu;vulkan"`), GCC 15 Debug ASan/UBSan `-Werror` (`21/21` `ctest`).

---

### Этап 10 *(выполнен, декабрь 2026)* — Скорость ≥ 90% от потолка железа и 0 Б scratch для квантизации
- **Честная калибровка потолков (`bench_vulkan`, `bench_cpu`, `bench_session --roofline`):** потолки измеряются на реальном железе до запуска плана (STREAM Read/Copy, FP32/FP64 FMA, BF16 VNNI, INT8 VNNI, CoopMat F16/BF16/INT8 с физическим пиннингом ядер CPU и защитой от гонок записи); `bench_session --roofline` выводит замеренные потолки, GB/s, TFLOPS, `%` потолка и размер scratch-арен при полной обратной совместимости CSV-вывода. Добавлен флаг `--f16-matmul` для CoopMat-префилла в F16/BF16.
- **Тайловая деквантизация VTQ с `0 Б` scratch (`src/formats/vtq/`):** удалён 2-стадийный `vtq_trellis_dequant_f16` (до 32 МиБ VRAM scratch); заменён одностадийным `vtq_trellis_prefill_coopmat_f16` (`BM=256, BN=64, BK=64`, `31.1 КиБ` SMEM, **`0 Б` VRAM scratch** — до **2.33×** быстрее на `T=64`, **1.96×** на `T=128`, **1.12×** на `T=512` на RTX 5070 Ti) и единым чистым C23 мульти-ISA ядром `vtq_trellis_cpu.c` (`base`/`avx2`/`avx512`, без `<immintrin.h>`, **2.3×–3.9×** на `base`, **1.14×–1.57×** на `avx2`, **1.31×–1.68×** на `avx512` до **2.99 TFLOPS**). Проверено невакуумными тестами `test_vtq_quant` (`scratch_bytes == 0`, `num_stages == 1`, `base`/`avx2`/`avx512`, `T=15/73/145`).
- **Оптимизации Vulkan (RTX 5070 Ti):**
  - Замена проливающего регистры `vk_gemm_f32_128x256` на double-buffered XOR-swizzled `vk_gemm_f32_128` (`BK=16`, `32 КиБ` SMEM, **1.49×–1.91×** ускорение F32 GEMM, `24.8–25.1 TFLOPS`); добавлены строгие F32-распаковывающие `vk_gemm_f32x_{f16w,bf16w}_f32` (**14.6×** ускорение strict-F32 F16/BF16 prefill); включён `Split-K` для CoopMat F16/BF16 (**+41%..+43%** на `T=128`) и `256T` `w8a8_64_k128` (**+38%** на `T=128`).
  - Слияние `LAYERNORM + LINEAR [+ GELU_TANH]` в `PIPE_LN_GEMV_F32` (`8 КиБ` SMEM, бит-в-бит 0 ULP, убирает 145 диспатчей/барьеров за токен в GPT-2-XL).
- **Оптимизации CPU (Ryzen 9 9950X, 16 потоков):**
  - Runtime-диспетчеризуемый **AVX-512 BF16 (`vdpbf16ps`) GEMM** внутри единого мульти-ISA `velri-lib/src/backend/cpu/kernels/linear.c` (**0** проливов на стек, **2.0×–2.2×** ускорение `BF16->F32` до **8.64 TFLOPS**).
  - Переносимый C23 8×8 векторизованный `pack_b`, `VELRI_MC=516` + next-slab L2 prefetch, CCD home-task bitmap в `velri_pool`, точный 2D `(panel, row)` балансировщик и универсальный `VELRI_REGION_MULTI_LINEAR` для всех плотных режимов (**+7.8%..+15.4%** F32 GEMM, **+8.8%..+8.9%** GPT-2-XL prefill).

**Проверено (RTX 5070 Ti + Ryzen 9 9950X 16t):**
- **Vulkan decode:** GPT-2-XL 1.5B F32 **90.4%–90.7%** STREAM (`8.74–8.77 ms/tok`, `114 tok/s`, хеш `ccbff7eb63b6dc95` бит-в-бит); Large `F32` **95.8%–99.6%**, `F16` **94.5%–97.3%**, `BF16` **94.0%–97.4%**, `W8A8` **87.0%–91.7%** (`951–977 tok/s`). **Vulkan prefill:** `F32` `p128`/`p512` **92.3% / 115.8%** PeakGEMM (`22.4 / 28.1 TFLOPS`), strict `F16`/`BF16` `p128` **91.4% / 94.8%**, `--f16-matmul` `p512` **93.6% / 91.1%** (`75.0 / 72.5 TFLOPS`; `bench_vulkan` `512×14336×4096`: **86.8 / 86.4 TFLOPS = 90.5% / 90.3% silicon**), `W8A8` `p512` **158.7 TFLOPS** (`110.6k tok/s`).
- **CPU decode (16t):** GPT-2-XL 1.5B F32 **93.2%–99.1%** STREAM (`66.1–66.5 GB/s`, `94.4–99.1 ms/tok`, точные хеши); Large `F32` **99.5%–101.5%**, `F16` **97.5%–102.7%**, `BF16` **94.1%–101.2%**, `W8A8` **90.9%–100.2%** (`78–90 tok/s`). **CPU prefill (16t):** GPT-2-XL `p512` **92.4%** PeakGEMM (`3.65 TFLOPS`), Large `p512` `F32`/`F16`/`BF16` **102.5% / 107.2% / 104.7%** (`4.40 / 4.71 / 4.63 TFLOPS`), `W8A8` `p512` **12.76 TFLOPS**.
- **Ворота качества:** 4 независимых ревью (финальные `PASS`), `check_architecture.py` (0 нарушений) + `test_check_architecture.py` (`23/23` OK), Clang 21 Release `-Werror` (`22/22` `ctest`), матрица Lego (`""`/`"cpu"`/`"vulkan"`/`"cpu;vulkan"`), GCC 15 Debug ASan/UBSan `-Werror` (`22/22` `ctest`, 0 ошибок и 0 предупреждений).

---

### Этап 11 — Продвинутые архитектуры
Сначала MoE (новые атомарные MatOps: `TOPK`, линейный слой с индексом эксперта, взвешенное сложение; блок MoE в движке и эмиттер региона в библиотеке), затем `GatedDeltaNet` (`SIGMOID`/`SOFTPLUS`/`EXP`, depthwise `CONV1D`, `CUMSUM`, треугольное решение, регион GDN, состояние в batch-движке). Позже: разреженное внимание (`QSA`), `Hyper-Connections`, `PLE`, низкобитное квантование и `velri-quantize`.

**Приёмка:** каждый механизм и полная модель совпадают с независимыми эталонными реализациями; общие блоки не содержат ветвлений по именам семейств моделей.

---

### Позже (без порядка)
- **Переносимость:** сборки и QEMU-тесты для AArch64/RISC-V, Windows (Clang + собственный пул потоков), Android NDK, тесты CPU-кернелов с guard-страницами.
- **Широта Vulkan:** замеры на GPU разных вендоров и Android; чистые слои валидации Vulkan и синхронизации.
- **Гибридное исполнение:** таблицы с диска (PLE), задержки передач p50/p99, проверка пиковой памяти при размещениях `vram`/`ram`/`disk`.
- **Сервинг:** спекулятивный декод (`MTP`), мультимодальные энкодеры (`ViT`, `Conformer`), адаптивное управление очередями с обратным давлением. *(Continuous batching с paged-KV, O(1) LRU переиспользование префикса и отмена при отключении клиента уже реализованы в `velri_batch_engine` и `apps/oai/`.)*
