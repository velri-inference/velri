cmake_minimum_required(VERSION 3.21)
project(velri VERSION 0.2.0 LANGUAGES C)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

include(CTest)
include(cmake/watch_alloc.cmake)

option(VELRI_BUILD_PROFILER "Build optional Linux LD --wrap diagnostic session profiler" OFF)
option(VELRI_BUILD_APPS "Build standalone Velri OpenAI server and CLI modules" ON)

# The computation library lives in this repository and also builds on its own.
set(VELRI_LIB_DEFAULT_SOURCE "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/velri-lib/CMakeLists.txt")
    set(VELRI_LIB_DEFAULT_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/velri-lib")
endif()
set(VELRI_LIB_SOURCE_DIR "${VELRI_LIB_DEFAULT_SOURCE}" CACHE PATH "Velri-lib source directory; empty uses an installed package")
if(VELRI_LIB_SOURCE_DIR)
    get_filename_component(VELRI_LIB_SOURCE_DIR "${VELRI_LIB_SOURCE_DIR}" ABSOLUTE
        BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(NOT EXISTS "${VELRI_LIB_SOURCE_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "VELRI_LIB_SOURCE_DIR must point to a Velri-lib checkout")
    endif()
    set(VELRI_LIB_BUILD_TESTS ${BUILD_TESTING} CACHE BOOL "Build dependency correctness tests")
    add_subdirectory("${VELRI_LIB_SOURCE_DIR}" velri-lib)
else()
    find_package(VelriLib 0.7.0 EXACT CONFIG REQUIRED)
endif()

add_subdirectory(third_party)

include(cmake/model_registry.cmake)

# Helper macro: discover weight container format plugins under a root directory.
# Excludes `test_*.c` from auto-discovery and auto-globbing so format tests never link into engines.
macro(velri_discover_formats_under _root_dir _out_list _seen_list)
    file(GLOB _fmt_candidates LIST_DIRECTORIES true CONFIGURE_DEPENDS "${_root_dir}/*")
    list(SORT _fmt_candidates)
    foreach(_fmt_dir IN LISTS _fmt_candidates)
        if(NOT IS_DIRECTORY "${_fmt_dir}")
            continue()
        endif()
        get_filename_component(_fmt_name "${_fmt_dir}" NAME)
        if(_fmt_name MATCHES "^\\.")
            continue()
        endif()
        set(_has_manifest OFF)
        if(EXISTS "${_fmt_dir}/format.cmake")
            set(_has_manifest ON)
        else()
            file(GLOB _fmt_probe_c LIST_DIRECTORIES false CONFIGURE_DEPENDS "${_fmt_dir}/*.c")
            list(FILTER _fmt_probe_c EXCLUDE REGEX "/test_[^/]*\\.c$")
            if(_fmt_probe_c)
                set(_has_manifest ON)
            endif()
        endif()
        if(NOT _has_manifest)
            continue()
        endif()
        if(NOT _fmt_name MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
            message(FATAL_ERROR "Invalid weight format directory name: ${_fmt_dir}")
        endif()
        if(_fmt_name IN_LIST ${_seen_list})
            message(FATAL_ERROR "Duplicate weight format '${_fmt_name}' at ${_fmt_dir}")
        endif()
        list(APPEND ${_out_list} "${_fmt_name}")
        list(APPEND ${_seen_list} "${_fmt_name}")
        set(_velri_format_dir_${_fmt_name} "${_fmt_dir}")
    endforeach()
endmacro()

macro(velri_attach_formats_to_target _target _fmt_list)
    set(VELRI_FORMAT_TARGET ${_target})
    foreach(_fmt_name IN LISTS ${_fmt_list})
        set(VELRI_FORMAT_NAME "${_fmt_name}")
        set(VELRI_FORMAT_DIR "${_velri_format_dir_${_fmt_name}}")
        set(VELRI_FORMAT_GEN_DIR "${velri_generated_include_dir}/formats/${_fmt_name}")
        if(EXISTS "${VELRI_FORMAT_DIR}/format.cmake")
            include("${VELRI_FORMAT_DIR}/format.cmake")
        else()
            file(GLOB _fmt_sources LIST_DIRECTORIES false CONFIGURE_DEPENDS "${VELRI_FORMAT_DIR}/*.c")
            list(FILTER _fmt_sources EXCLUDE REGEX "/test_[^/]*\\.c$")
            list(SORT _fmt_sources)
            target_sources(${VELRI_FORMAT_TARGET} PRIVATE ${_fmt_sources})
        endif()
    endforeach()
endmacro()

# Discover production weight container format plugins strictly from src/formats/*/.
# Test-only formats under tests/formats/*/ are discovered separately into `velri_test_formats`
# so they NEVER link into `velri_engine` or shipped apps.
set(VELRI_DISCOVERED_FORMATS "")
set(_velri_all_seen_formats "")
velri_discover_formats_under("${CMAKE_CURRENT_SOURCE_DIR}/src/formats"
    VELRI_DISCOVERED_FORMATS _velri_all_seen_formats)
velri_generate_formats_header("${velri_generated_include_dir}/formats.h" VELRI_DISCOVERED_FORMATS)

if(NOT WIN32)
    find_package(Threads REQUIRED)
endif()

# Strict acyclic Velri engine layers:
#   velri_engine (prod) / velri_test_formats (tests only)
#     -> velri_formats_prod (src/formats/*/)
#     -> velri_engine_support (json, config, models, format_helpers)
#     -> VelriLib::velri
add_library(velri_engine_support STATIC
    src/json/json.c
    src/blocks/model_builder.c
    src/blocks/manifest.c
    src/blocks/norm.c
    src/blocks/embedding.c
    src/blocks/attention.c
    src/blocks/mlp.c
    src/blocks/hyper_conn.c
    src/blocks/gdn.c
    src/blocks/ple.c
    src/blocks/lm_head.c
    src/blocks/pre_norm.c
    src/config/inspect.c
    src/config/config_parse.c
    src/config/placement_rules.c
    src/config/placement_resolve.c
    src/config/placement_inspect.c
    src/formats/format_helpers.c
    src/models/layers.c
    src/models/layers/gdn_layer.c
    src/models/layers/qsa_layer.c
    ${velri_arch_modules}
    src/models/arch_registry.c
)
target_include_directories(velri_engine_support
    PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${velri_generated_include_dir}"
)
target_link_libraries(velri_engine_support PRIVATE VelriLib::velri)
if(NOT WIN32)
    target_link_libraries(velri_engine_support PRIVATE Threads::Threads)
endif()
if(UNIX)
    target_link_libraries(velri_engine_support PRIVATE m)
endif()
velri_strict_target(velri_engine_support)

if(VELRI_DISCOVERED_FORMATS)
    add_library(velri_formats_prod STATIC)
    target_include_directories(velri_formats_prod
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
                "${CMAKE_CURRENT_SOURCE_DIR}/src"
                "${velri_generated_include_dir}"
    )
    target_link_libraries(velri_formats_prod PUBLIC velri_engine_support PRIVATE VelriLib::velri)
    velri_strict_target(velri_formats_prod)
    velri_attach_formats_to_target(velri_formats_prod VELRI_DISCOVERED_FORMATS)
else()
    add_library(velri_formats_prod INTERFACE)
    target_link_libraries(velri_formats_prod INTERFACE velri_engine_support)
endif()

add_library(velri_engine_rt OBJECT
    src/tokenizer/tok_unicode.c
    src/tokenizer/tok_norm.c
    src/tokenizer/tok_fastpath.c
    src/tokenizer/tok_pretok.c
    src/tokenizer/tok_added.c
    src/tokenizer/tok_model_bpe.c
    src/tokenizer/tok_model_unigram.c
    src/tokenizer/tok_model_wp_wl.c
    src/tokenizer/tok_postproc.c
    src/tokenizer/tok_decoder.c
    src/tokenizer/formats/formats_common.c
    src/tokenizer/formats/hf.c
    src/tokenizer/formats/sentencepiece.c
    src/tokenizer/formats/tiktoken.c
    src/tokenizer/tokenizer.c
    src/runtime/sampler.c
    src/runtime/context.c
    src/runtime/model.c
    src/runtime/weights.c
    src/runtime/program.c
    src/runtime/session.c
    src/runtime/batch.c
)
set_target_properties(velri_engine_rt PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(velri_engine_rt
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${velri_generated_include_dir}"
)
target_link_libraries(velri_engine_rt PRIVATE VelriLib::velri velri_oniguruma velri_utf8proc)
velri_strict_target(velri_engine_rt)

# Production Velri engine: links ONLY production formats (`src/formats/*/`).
add_library(velri_engine STATIC
    src/formats/format_registry.c
    $<TARGET_OBJECTS:velri_engine_rt>
)
target_include_directories(velri_engine
    PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${velri_generated_include_dir}"
)
target_link_libraries(velri_engine
    PUBLIC  velri_formats_prod velri_engine_support
    PRIVATE VelriLib::velri velri_oniguruma velri_utf8proc
)
if(NOT WIN32)
    target_link_libraries(velri_engine PRIVATE Threads::Threads)
endif()
velri_strict_target(velri_engine)

if(VELRI_BUILD_APPS)
    add_subdirectory(apps/oai)
    add_subdirectory(apps/cli)
endif()

if(VELRI_BUILD_PROFILER AND NOT VELRI_BUILD_BENCHMARKS)
    message(FATAL_ERROR "VELRI_BUILD_PROFILER requires VELRI_BUILD_BENCHMARKS=ON")
endif()

if(VELRI_BUILD_BENCHMARKS)
    add_executable(bench_session tools/bench_session.c)
    target_include_directories(bench_session PRIVATE tests/runtime)
    target_link_libraries(bench_session PRIVATE velri_engine VelriLib::velri)
    velri_strict_target(bench_session)

    if("exl3" IN_LIST VELRI_DISCOVERED_FORMATS)
        add_executable(bench_exl3 tools/bench_exl3.c)
        target_include_directories(bench_exl3 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(bench_exl3 PRIVATE velri_engine VelriLib::velri)
        if(UNIX)
            target_link_libraries(bench_exl3 PRIVATE m)
        endif()
        velri_strict_target(bench_exl3)
    endif()
endif()

if(VELRI_BUILD_PROFILER AND TARGET bench_session AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_subdirectory(tools/profile)
endif()

# Integration, Module, Runtime & Architectural Boundary Tests
if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME arch_boundaries
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_architecture.py")
    add_test(NAME check_architecture_unit
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_check_architecture.py")

    find_package(Git QUIET)
    if(Git_FOUND)
        add_test(NAME boundary_history_unit
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_boundary_history.py")
    endif()
    add_test(NAME module_tests_unit
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_module_tests.py")

    add_executable(test_json_scanner tests/json/test_json_scanner.c src/json/json.c)
    target_include_directories(test_json_scanner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(UNIX)
        target_link_libraries(test_json_scanner PRIVATE m)
    endif()
    velri_strict_target(test_json_scanner)
    add_test(NAME json_scanner COMMAND test_json_scanner)

    add_executable(test_platform_os tests/platform/test_platform_os.c)
    target_include_directories(test_platform_os PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_platform_os PRIVATE VelriLib::velri)
    velri_strict_target(test_platform_os)
    add_test(NAME platform_os COMMAND test_platform_os)

    add_executable(velri_tok_fuzz_cli tests/tokenizer/tok_fuzz_cli.c)
    target_include_directories(velri_tok_fuzz_cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(velri_tok_fuzz_cli PRIVATE velri_engine velri_oniguruma)
    velri_strict_target(velri_tok_fuzz_cli)

    add_executable(test_tokenizer_spec tests/tokenizer/test_tokenizer_spec.c)
    target_include_directories(test_tokenizer_spec PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_tokenizer_spec PRIVATE velri_engine VelriLib::velri velri_oniguruma)
    target_compile_definitions(test_tokenizer_spec PRIVATE
        VELRI_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    velri_strict_target(test_tokenizer_spec)
    add_test(NAME tokenizer_spec COMMAND test_tokenizer_spec)

    if("cpu" IN_LIST VELRI_LIB_BACKENDS)
        add_executable(test_velri_lib tests/integration/velri_lib.c)
        target_link_libraries(test_velri_lib PRIVATE VelriLib::velri)
        velri_strict_target(test_velri_lib)
        add_test(NAME velri_lib_integration COMMAND test_velri_lib)

        add_executable(test_gpt2_blocks tests/models/test_gpt2_blocks.c)
        target_include_directories(test_gpt2_blocks PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(test_gpt2_blocks PRIVATE velri_engine VelriLib::velri)
        velri_strict_target(test_gpt2_blocks)
        add_test(NAME gpt2_blocks COMMAND test_gpt2_blocks)

        add_executable(test_qwen4_blocks tests/models/test_qwen4_blocks.c)
        target_include_directories(test_qwen4_blocks PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        target_link_libraries(test_qwen4_blocks PRIVATE velri_engine VelriLib::velri)
        velri_strict_target(test_qwen4_blocks)
        add_test(NAME qwen4_blocks COMMAND test_qwen4_blocks)

        foreach(case blocks/test_builder config/test_config_rules models/test_layer_inputs)
            get_filename_component(name "${case}" NAME)
            add_executable(${name} "tests/${case}.c")
            target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
            target_link_libraries(${name} PRIVATE velri_engine_support VelriLib::velri)
            target_compile_definitions(${name} PRIVATE VELRI_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
            velri_strict_target(${name})
            add_test(NAME ${name} COMMAND ${name})
        endforeach()

        velri_watch_test_allocations(test_layer_inputs)

        add_executable(test_config_placement tests/config/test_config_placement.c)
        target_include_directories(test_config_placement PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(test_config_placement PRIVATE velri_engine VelriLib::velri)
        target_compile_definitions(test_config_placement PRIVATE
            VELRI_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        velri_strict_target(test_config_placement)
        add_test(NAME config_placement COMMAND test_config_placement)

        add_executable(test_engine_runtime tests/runtime/test_engine_runtime.c)
        target_include_directories(test_engine_runtime PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(test_engine_runtime PRIVATE velri_engine)
        target_compile_definitions(test_engine_runtime PRIVATE
            VELRI_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        velri_strict_target(test_engine_runtime)
        add_test(NAME engine_runtime COMMAND test_engine_runtime)

        if(VELRI_BUILD_APPS)
            add_executable(test_oai_server tests/apps/test_oai_server.c)
            target_link_libraries(test_oai_server PRIVATE velri_oai velri_engine)
            if(WIN32)
                target_link_libraries(test_oai_server PRIVATE ws2_32)
            endif()
            velri_strict_target(test_oai_server)
            add_test(NAME oai_server COMMAND test_oai_server)
        endif()
    endif()

    # Separate test-only format library (`velri_test_formats`) discovering `tests/formats/*/`
    # on top of production formats. Never linked by `velri_engine` or apps.
    set(VELRI_TEST_FORMATS "")
    velri_discover_formats_under("${CMAKE_CURRENT_SOURCE_DIR}/tests/formats"
        VELRI_TEST_FORMATS _velri_all_seen_formats)
    set(_velri_test_format_gen_dir "${velri_generated_include_dir}/test_formats")
    set(_velri_all_formats ${VELRI_DISCOVERED_FORMATS} ${VELRI_TEST_FORMATS})
    velri_generate_formats_header("${_velri_test_format_gen_dir}/formats.h" _velri_all_formats)

    add_library(velri_test_formats STATIC
        src/formats/format_registry.c
        $<TARGET_OBJECTS:velri_engine_rt>
    )
    target_include_directories(velri_test_formats
        PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
        PRIVATE "${_velri_test_format_gen_dir}"
                "${CMAKE_CURRENT_SOURCE_DIR}/src"
                "${velri_generated_include_dir}"
    )
    target_link_libraries(velri_test_formats
        PUBLIC  velri_formats_prod velri_engine_support
        PRIVATE VelriLib::velri velri_oniguruma velri_utf8proc
    )
    if(NOT WIN32)
        target_link_libraries(velri_test_formats PRIVATE Threads::Threads)
    endif()
    velri_strict_target(velri_test_formats)
    if(VELRI_TEST_FORMATS)
        velri_attach_formats_to_target(velri_test_formats VELRI_TEST_FORMATS)
    endif()
    set(VELRI_FORMAT_TEST_ENGINE velri_test_formats)

    foreach(_fmt_name IN LISTS _velri_all_formats)
        set(VELRI_FORMAT_NAME "${_fmt_name}")
        set(VELRI_FORMAT_DIR "${_velri_format_dir_${_fmt_name}}")
        set(VELRI_FORMAT_GEN_DIR "${velri_generated_include_dir}/formats/${_fmt_name}")
        if(EXISTS "${VELRI_FORMAT_DIR}/tests.cmake")
            include("${VELRI_FORMAT_DIR}/tests.cmake")
        endif()
    endforeach()

    if(VELRI_TEST_SANITIZER_ENV)
        get_directory_property(_root_tests TESTS)
        foreach(_t IN LISTS _root_tests)
            set_property(TEST "${_t}" APPEND PROPERTY ENVIRONMENT "${VELRI_TEST_SANITIZER_ENV}")
        endforeach()
    endif()
endif()
