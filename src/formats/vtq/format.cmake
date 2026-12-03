# `.vtq` v2 weight container format plugin build rules.
# Included automatically by the root CMakeLists.txt format auto-discovery.

# Optional `.vtq` SPIR-V compute plugin shaders (compiled via velri-lib's shared
# slangc + embed_spv only when the Vulkan backend brick is enabled).
set(VELRI_VTQ_HAS_SPIRV 0)
set(VELRI_VTQ_SPV_HEADER "")
if("vulkan" IN_LIST VELRI_LIB_BACKENDS)
    velri_require_slangc()
    velri_find_spirv_val()
    set(_vtq_spv_dir "${VELRI_FORMAT_GEN_DIR}/vtq_spv")
    file(MAKE_DIRECTORY "${_vtq_spv_dir}")
    set(_vtq_slang "${VELRI_FORMAT_DIR}/kernels/vtq_trellis.slang")
    set(_vtq_const "${VELRI_FORMAT_DIR}/vtq_trellis_constants.h")
    set(_vtq_entries vtq_trellis_linear_f32 vtq_trellis_dequant_f16 vtq_trellis_gather_f32)
    set(_vtq_spvs "")
    foreach(_e IN LISTS _vtq_entries)
        set(_spv "${_vtq_spv_dir}/${_e}.spv")
        set(_val_cmd)
        if(VELRI_SPIRV_VAL)
            set(_val_cmd COMMAND "${VELRI_SPIRV_VAL}" --target-env vulkan1.3 "${_spv}")
        endif()
        add_custom_command(
            OUTPUT "${_spv}"
            COMMAND "${VELRI_SLANGC}" "${_vtq_slang}"
                -I "${VELRI_FORMAT_DIR}"
                ${VELRI_SPIRV_SLANGC_FLAGS}
                -entry "${_e}" -stage compute -o "${_spv}"
            ${_val_cmd}
            DEPENDS "${_vtq_slang}" "${_vtq_const}"
            COMMENT "VTQ plugin Slang SPIR-V: ${_e}.spv"
            VERBATIM
        )
        list(APPEND _vtq_spvs "${_spv}")
    endforeach()
    set(VELRI_VTQ_SPV_HEADER "${VELRI_FORMAT_GEN_DIR}/vtq_trellis_spv.h")
    string(JOIN ";" _vtq_entry_arg ${_vtq_entries})
    add_custom_command(
        OUTPUT "${VELRI_VTQ_SPV_HEADER}"
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_DIR=${_vtq_spv_dir}"
            "-DOUTPUT_HEADER=${VELRI_VTQ_SPV_HEADER}"
            "-DENTRY_LIST=${_vtq_entry_arg}"
            -P "${VELRI_EMBED_SPV_SCRIPT}"
        DEPENDS ${_vtq_spvs} "${VELRI_EMBED_SPV_SCRIPT}"
        COMMENT "Embedding VTQ SPIR-V plugin shaders -> ${VELRI_VTQ_SPV_HEADER}"
        VERBATIM
    )
    set(VELRI_VTQ_HAS_SPIRV 1)
    target_include_directories(${VELRI_FORMAT_TARGET} PRIVATE "${VELRI_FORMAT_GEN_DIR}")
endif()

include(CheckCSourceCompiles)
set(VELRI_VTQ_X86_AVX2 0)
check_c_source_compiles("
#if !defined(__x86_64__) && !defined(_M_X64)
#error Not x86-64
#endif
int main(void) { return 0; }
" _velri_vtq_is_x86_64)
if(_velri_vtq_is_x86_64)
    set(VELRI_VTQ_X86_AVX2 1)
endif()

target_sources(${VELRI_FORMAT_TARGET} PRIVATE
    "${VELRI_FORMAT_DIR}/vtq.c"
    "${VELRI_FORMAT_DIR}/vtq_codec.c"
    "${VELRI_FORMAT_DIR}/vtq_trellis_host.c"
    "${VELRI_FORMAT_DIR}/vtq_ext.c"
    ${VELRI_VTQ_SPV_HEADER}
)

if(VELRI_VTQ_X86_AVX2)
    add_library(velri_vtq_trellis_avx2 OBJECT "${VELRI_FORMAT_DIR}/vtq_trellis_avx2.c")
    set_target_properties(velri_vtq_trellis_avx2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(velri_vtq_trellis_avx2 PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${velri_generated_include_dir}")
    target_link_libraries(velri_vtq_trellis_avx2 PRIVATE VelriLib::velri)
    velri_strict_target(velri_vtq_trellis_avx2)
    if(MSVC OR CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(velri_vtq_trellis_avx2 PRIVATE /arch:AVX2)
    else()
        target_compile_options(velri_vtq_trellis_avx2 PRIVATE -mavx2 -mfma)
    endif()
    target_sources(${VELRI_FORMAT_TARGET} PRIVATE $<TARGET_OBJECTS:velri_vtq_trellis_avx2>)
endif()

target_compile_definitions(${VELRI_FORMAT_TARGET} PRIVATE
    VELRI_VTQ_HAS_SPIRV=${VELRI_VTQ_HAS_SPIRV}
    VELRI_VTQ_X86_AVX2=${VELRI_VTQ_X86_AVX2}
)
