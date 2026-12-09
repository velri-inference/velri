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

### Этап 11 *(выполнен, декабрь 2026)* — Qwen4, 20 чистых MatOps, `store: "disk"` и 4-уровневая модульность
- **20 чистых MatOps + `VELRI_OP_CUSTOM`:** добавлены `CONV1D`, `DELTA_RULE`, `TOPK`, `INDEXED_LINEAR`, `AXIS_OP`, групповой `RMSNORM`, разреженный `SDPA`/`MASK`, `SIGMOID`/`SOFTPLUS`/`SIGNED_SQRT`/`EXP` на CPU (мульти-ISA C23), Vulkan (GLSL 460) и `minimal_matops`.
- **Zero-copy NVMe `store: "disk"`:** 64-битный потоковый `pread` (`src/formats/vtq/vtq_disk.c`) для многогигабайтных таблиц (`ple/table` 20 GiB, `input-layer`) с `0 Б` аллокаций в RAM/VRAM и `0 Б` в горячем пути.
- **Упакованный MoE VTQ v2 (`vtq.moe_trellis_16x256`) и автозагрузка соседнего `tiktoken.model`.**
- **4-уровневая архитектура моделей:** чистые MatOps → переиспользуемые `src/blocks/` (`hyper_conn`, `gdn`, `ple`, `mlp`, `attention`/QSA) → переиспользуемые слои `src/models/layers/` (`gdn_layer.c`, `qsa_layer.c`) → декларативная 113-строчная `src/models/arch/qwen4.c` (`qwen4_moe` / `Qwen4-35B-A3B` и плотная `qwen4` / `Qwen4-27B`).

**Проверено:** паритет с PyTorch `<= 7e-7` против официального `modeling_qwen4_moe.py` (CPU и Vulkan), `disk` vs `ram:0` = `0.00`, живой прогон `Qwen4-35B-A3B-VTQ` (`3.50 bpw`, `36 GiB`) на RTX 5070 Ti + 9950X включая Needle-in-a-Haystack на 2 248 токенов (`> indexer_budget=2048`), `check_architecture.py` (0 нарушений), Clang Release (`23/23`), матрица Lego, GCC Debug ASan/UBSan/LSan (`23/23`, 0 утечек).

---

### Этап 12 *(выполнен, декабрь 2026)* — Оптимизация Qwen4 и VTQ MoE к потолку железа
- **Аппаратный профайлер и бенчмарк VTQ/GDN (`profile_session`, `tools/profile/summarize.py`, `tools/bench_vtq.c`):** пооперационные аппаратные GPU-метки Vulkan и замеры CPU с честной калибровкой потолков STREAM/GEMM/CoopMat и автономным бенчмарком dense/MoE VTQ + `DELTA_RULE`.
- **Единая деквантизация VTQ v2 для всех 22 кодов формата (`src/formats/vtq/`):**
  - **Vulkan:** унифицированный `uvec4` bit-parallel SWAR Galois декод (`linear_sg32_f32` + `moe_decode_sg32_f32`) и `CoopMat F16` префилл (`0 Б` scratch на деквантизацию) для всех `nl=16` форматов (`k=2..6`, `VTQ_150..600`, включая `VTQ_300` — `88.5%` живого MoE в Qwen4), вынос ротации MoE и группированный `CoopMat F16` префилл MoE (`0 Б` scratch).
  - **CPU:** единое мульти-ISA чистое C23-ядро (`base`/`avx2`/`avx512`, без `<immintrin.h>`) с 4-строчным `vpshufb` LUT-декодом для `VTQ_300`, `VTQ_350`, `VTQ_450` и `VTQ_150`.
- **Полный захват Vulkan launch-graph и ядра GDN/BF16 (`velri-lib/src/backend/vulkan/`):** захват `SLICE_WRITE`, `BMM_SEQ_NT`, `TOPK`, `vtq.moe_*` и `DELTA_RULE` в launch-graph; безутечный `DELTA_RULE` decode (`85.3%` STREAM) и chunkwise WY prefill (`544.9k tok/s`); Split-K для `F32xBF16W` GEMV.
- **Последовательный `O_DIRECT` стриминг `.vtq_moe.data` и асинхронный префетч метаданных (`src/formats/vtq/`, `src/runtime/program.c`, `src/platform/`):** отсортированный по смещению в контейнере `O_DIRECT` стриминг напрямую в весовые буферы Vulkan/CPU (`0 Б` промежуточных RAM-буферов) + пакетный `MADV_WILLNEED` префетч для разбросанных `.vtq.slices`/`.vtq_moe.meta`.

- **Канонические модельно-независимые регионы и раздельные планы decode/prefill (`velri-lib/src/graph/regions.c`, `velri-lib/src/backend/vulkan/`, `src/runtime/{program,session}.c`):** добавлены 5 канонических регионов (`STREAM_MIX`, `STREAM_COMBINE`, `RECURRENT_GATE`, `CONV1D_ACT`, `GATED_RMSNORM`) + strided 3D `GATED_ACT` (0 новых `velri_op_kind`, 0 новых `.comp`-файлов), Wave32 регистровый `TOPK`, 2-проходной регистровый `ORTHO_DCT_FWHT`, векторизованный `vec4` `ATTENTION_SPARSE` и автоматическое разделение на `max_t=1` decode + `max_t=chunk` prefill планы с общими весами и состоянием (`2 431 → 1 381` decode-опсов).
- **Облегчённые GPU VTQ-кернелы (`src/formats/vtq/`):** единый `vtq_unpack_u16_swar` для dense, компактный (`4.6 KiB` SMEM, 6 WG/SM) `16×256` `lane = 2*g + hc` супертайл `int8_t s_joint[4096]` Zero-Galois-ALU для MoE decode + адаптивный `4` банды/WG `moe_down` (`lm_head` `370.7 GB/s`, `prefill_qkv` `39.9 TF`, `prefill_out` `23.0 TF`, `moe_gu_vtq300` `232.7 GB/s` / `12.3 TF`, `moe_dn_vtq300` `163.9 GB/s` / `10.3 TF`).

**Проверено (RTX 5070 Ti + Ryzen 9 9950X 15t):**
- **Живая `Qwen4-35B-A3B-VTQ` (`3.50 bpw`, `ple/embed: disk`):**
  - **`40/40` Full GPU (`14.23 GiB` VRAM, `0` CPU-переносов):** декод **`75.07 tok/s`** (`13.32 ms/tok`, пик **`75.60 tok/s`** — **7.15×** к `10.5 tok/s` Этапа 11), префилл (`p512`) **`1 655.89 tok/s`** (`309.20 ms`, `9.42 TFLOPS` — **62.1×** к `26.7 tok/s` Этапа 11).
  - **`37/40` гибрид GPU+CPU:** декод **`64.76 tok/s`** (`15.44 ms/tok`, пик `65.09 tok/s`), префилл (`p512`) **`1 063.73 tok/s`** (`481.33 ms`), холодная загрузка **`6.95 с`** (`2.24 GB/s`, пик RSS `1.61 GiB` — **4.8×** к `33.3 с` Этапа 11), бит-в-бит хеши траекторий (`28347b9c671df950`, `ad3ff3c29548282d`).
- **`bench_vtq`:** Vulkan dense `qkv` `272.0 GB/s` / `39.90 TFLOPS`, `out` `222.0 GB/s` / `22.98 TFLOPS`, `lm_head` `370.7 GB/s`, MoE `VTQ_300` `gate_up` decode `0.0288 ms` (`232.7 GB/s`) / prefill `1.396 ms` (`12.31 TFLOPS`), `down` decode `0.0206 ms` (`163.9 GB/s`) / prefill `0.836 ms` (`10.28 TFLOPS`), `DELTA_RULE` decode `0.0063 ms` (`675.5 GB/s`, **85.3% STREAM**) / prefill `0.940 ms` (**544.9k tok/s**); CPU 15t dense до `42.56 GB/s` / `2.75 TFLOPS`, MoE `VTQ_300` `gate_up` decode `0.167 ms` (`40.11 GB/s`, `60.0%` STREAM, `diff = 0.00`), `DELTA_RULE` prefill `2.07 ms` (`247.4k tok/s`).
- **Ворота качества:** CPU-vs-GPU паритет всех 22 кодов VTQ (`test_vtq_quant`), `check_architecture.py` (0 нарушений) + `test_check_architecture.py`, Clang 21 Release `-Werror` (`23/23` `ctest`), матрица Lego (`""`/`"cpu"`/`"vulkan"`/`"cpu;vulkan"`), GCC 15 Debug ASan/UBSan/LSan `-Werror` (`23/23` `ctest`, 0 ошибок и утечек).

---

### Этап 13 — Новые семейства архитектур (`Qwen3.5`, `Gemma 4`, …)
Расширение декларативных архитектур в `src/models/arch/` строго поверх общих `src/blocks/` и `src/models/layers/` (без ветвлений по именам моделей в общих блоках): **`Qwen3.5`**, **`Gemma 4`** и смежные гибридные/MoE/sliding-window семейства с верификацией против официальных эталонов PyTorch на CPU и Vulkan.

---

### Этап 14 — Мультимодальность (Изображения и Аудио)
Нативные C23 + GLSL 460 мультимодальные энкодеры поверх MatOps `velri-lib`:
- **Изображения (Vision):** `ViT` patch embedding (многомерные 3D/5D conv-веса уже поддержаны через `VELRI_FORMAT_MAX_RANK = 8`), блоки vision-трансформера и проекторы в поток эмбеддингов декодера.
- **Аудио:** расчёт мел-спектрограмм и аудио-энкодер (`Conformer` и др.).
- Сквозная поддержка мультимодальных входов через публичный C API (`include/velri/velri.h`), CLI и OpenAI-совместимый сервер (`apps/oai/`).

---

### Этап 15 — Спекулятивный декод (`MTP`)
Multi-Token Prediction (`MTP`) на базе нативных весов `mtp.*` в чекпоинтах (например, MTP-головы Qwen4): лёгкая черновая генерация, верификация пачкой за один проход, строго эквивалентное (lossless) принятие токенов для greedy/sampling и корректный откат KV-кэша и рекуррентных состояний (`GDN`/conv) при отклонении черновых токенов.

---

### Этап 16 — Полноценный батчинг запросов и опциональное 3-уровневое кэширование (`VRAM → RAM → Disk`)
- **Полноценный multi-request батчинг:** расширение `velri_batch_engine` и continuous batching в `apps/oai/` на все гибридные, MoE, sparse-attention (`QSA`) и рекуррентные (`GDN`/conv) архитектуры с адаптивными политиками очереди и одновременным планированием decode/prefill слотов.
- **Опциональное 3-уровневое кэширование (`vram → ram → disk`):** настраиваемая трёхуровневая иерархия KV- и префикс-кэша с асинхронным вытеснением и подкачкой между VRAM, RAM и NVMe-диском для переиспользования длинных префиксов между запросами и перезапусками сервера при строгом контроле лимитов памяти и `0 Б` аллокаций в горячем пути.

---

### Этап 17 — Удобная CLI с автоподбором параметров (в духе `ollama`)
Эргономичный zero-config запуск (`velri run <model>`, `velri serve <model>`):
- Автоматическое определение железа (свободная VRAM, объём RAM, пропускная способность NVMe, физические ядра и ISA CPU) и автоподбор оптимальной раскладки и параметров (`store`/`compute`/`kv-cache`/`ple/table: disk`/`prefill-chunk-size`/`threads`/сплит слоёв), чтобы модель стартовала вблизи потолка железа «из коробки» без ручного написания JSON.
- Полный декларативный JSON-конфиг сохраняется как явный override для тонкой настройки и воспроизводимых деплоев.

---

### Позже (без порядка)
- **Переносимость:** сборки и QEMU-тесты для AArch64/RISC-V, Windows (Clang + собственный пул потоков), Android NDK, тесты CPU-кернелов с guard-страницами.
- **Широта Vulkan:** замеры на GPU разных вендоров и Android; чистые слои валидации Vulkan и синхронизации.
- **Будущие бэкенды:** опциональные самодостаточные кирпичики CUDA C++ (`velri-lib/src/backend/cuda/`) или Metal при необходимости.
