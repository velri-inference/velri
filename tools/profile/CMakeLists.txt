# Optional Linux LD --wrap diagnostic profiler (decoupled from root CMakeLists.txt).
add_executable(profile_session
    "${CMAKE_SOURCE_DIR}/tools/bench_session.c"
    session_trace.c
)
target_include_directories(profile_session PRIVATE
    "${CMAKE_SOURCE_DIR}/tests/runtime"
    "${CMAKE_SOURCE_DIR}/src"
)
target_link_libraries(profile_session PRIVATE velri_engine VelriLib::velri)
target_link_options(profile_session PRIVATE
    "LINKER:--wrap=velri_session_step"
    "LINKER:--wrap=velri_sampler_sample"
)
if("cpu" IN_LIST VELRI_LIB_BACKENDS)
    target_compile_definitions(profile_session PRIVATE TRACE_CPU=1)
    target_link_options(profile_session PRIVATE "LINKER:--wrap=velri_backend_cpu_vtable")
endif()
if("vulkan" IN_LIST VELRI_LIB_BACKENDS)
    target_sources(profile_session PRIVATE session_trace_vk.c)
    target_compile_definitions(profile_session PRIVATE TRACE_VULKAN=1)
    target_include_directories(profile_session PRIVATE
        "${VELRI_LIB_SOURCE_DIR}/src/backend/vulkan"
        "${VELRI_LIB_SOURCE_DIR}/src/core"
        "${VELRI_LIB_SOURCE_DIR}/src/ops"
        "${VELRI_LIB_SOURCE_DIR}/src/platform"
        "${VELRI_LIB_SOURCE_DIR}/src/math"
        "${CMAKE_BINARY_DIR}/velri-lib/generated/vulkan"
        "${VELRI_VULKAN_INCLUDE_DIR}"
    )
    target_link_options(profile_session PRIVATE
        "LINKER:--wrap=velri_backend_vulkan_vtable"
        "LINKER:--wrap=velri_vk_record_encoded_dispatches"
        "LINKER:--wrap=velri_vk_record_readback"
    )
endif()
velri_strict_target(profile_session)
