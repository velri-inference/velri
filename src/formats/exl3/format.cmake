# EXL3 native HuggingFace safetensors weight container format plugin build rules.
# Included automatically by the root CMakeLists.txt format auto-discovery.

set(VELRI_EXL3_HAS_SPIRV 0)
set(VELRI_EXL3_SPV_HEADER "")
if("vulkan" IN_LIST VELRI_LIB_BACKENDS)
    velri_find_spirv_val()
    velri_find_glsl_compiler()
    set(_exl3_spv_dir "${VELRI_FORMAT_GEN_DIR}/exl3_spv")
    file(MAKE_DIRECTORY "${_exl3_spv_dir}")
    set(_exl3_lin_comp "${VELRI_FORMAT_DIR}/kernels/exl3_linear.comp")
    set(_exl3_moe_comp "${VELRI_FORMAT_DIR}/kernels/exl3_moe.comp")
    set(_exl3_gated_comp "${VELRI_FORMAT_DIR}/kernels/exl3_gated.comp")
    set(_exl3_common "${VELRI_FORMAT_DIR}/kernels/exl3_common.glsl")
    set(_exl3_const "${VELRI_FORMAT_DIR}/exl3_constants.h")

    set(_exl3_lin_entries
        exl3_gemv_mul1
        exl3_gemv_mul1_k14
        exl3_gemv_fp_f32
        exl3_splitk_reduce_had128
        exl3_had128_f16
        exl3_gemm_coopmat_f16
        exl3_gemm_coopmat_mul1_f16
        exl3_gemm_coopmat_mul1_k14
    )
    set(_exl3_moe_entries
        exl3_moe_gemv
        exl3_moe_mul1
        exl3_moe_fp_f32
        exl3_moe_reduce_f32
        exl3_moe_prefill_group
        exl3_moe_prefill_had128
        exl3_moe_prefill_coopmat_f16
        exl3_moe_prefill_cm_mul1_k6
    )
    set(_exl3_gated_entries
        exl3_gated_gemv_mul1
        exl3_gated_gemv_mul1_k14
        exl3_gated_gemv_fp_f32
        exl3_gated_splitk_reduce
        exl3_gated_had128_f16
        exl3_gated_gemm_coopmat_f16
        exl3_gated_gemm_coopmat_mul1_f16
        exl3_gated_gemm_coopmat_mul1_k14
    )
    set(_exl3_all_entries ${_exl3_lin_entries} ${_exl3_moe_entries} ${_exl3_gated_entries})
    set(_exl3_spvs "")

    foreach(_e IN LISTS _exl3_lin_entries)
        set(_spv "${_exl3_spv_dir}/${_e}.spv")
        set(_defs "EXL3_ENTRY_${_e}=1")
        if(_e STREQUAL "exl3_gemv_mul1_k14" OR _e STREQUAL "exl3_gemm_coopmat_mul1_k14")
            list(APPEND _defs "EXL3_FIXED_K2=14")
        endif()
        velri_add_glsl_spv_command(
            SOURCE "${_exl3_lin_comp}"
            OUTPUT "${_spv}"
            INCLUDE_DIRS "${VELRI_FORMAT_DIR}" "${VELRI_FORMAT_DIR}/kernels"
            DEFINES ${_defs}
            DEPENDS "${_exl3_const}" "${_exl3_common}"
            COMMENT "EXL3 plugin GLSL 460 SPIR-V: ${_e}.spv"
        )
        list(APPEND _exl3_spvs "${_spv}")
    endforeach()

    foreach(_e IN LISTS _exl3_moe_entries)
        set(_spv "${_exl3_spv_dir}/${_e}.spv")
        set(_defs "EXL3_ENTRY_${_e}=1")
        if(_e STREQUAL "exl3_moe_mul1")
            list(APPEND _defs "EXL3_FIXED_K2=6")
        endif()
        velri_add_glsl_spv_command(
            SOURCE "${_exl3_moe_comp}"
            OUTPUT "${_spv}"
            INCLUDE_DIRS "${VELRI_FORMAT_DIR}" "${VELRI_FORMAT_DIR}/kernels"
            DEFINES ${_defs}
            DEPENDS "${_exl3_const}" "${_exl3_common}"
            COMMENT "EXL3 plugin GLSL 460 SPIR-V: ${_e}.spv"
        )
        list(APPEND _exl3_spvs "${_spv}")
    endforeach()

    foreach(_e IN LISTS _exl3_gated_entries)
        set(_spv "${_exl3_spv_dir}/${_e}.spv")
        set(_defs "EXL3_ENTRY_${_e}=1")
        if(_e STREQUAL "exl3_gated_gemv_mul1_k14" OR _e STREQUAL "exl3_gated_gemm_coopmat_mul1_k14")
            list(APPEND _defs "EXL3_FIXED_K2=14")
        endif()
        velri_add_glsl_spv_command(
            SOURCE "${_exl3_gated_comp}"
            OUTPUT "${_spv}"
            INCLUDE_DIRS "${VELRI_FORMAT_DIR}" "${VELRI_FORMAT_DIR}/kernels"
            DEFINES ${_defs}
            DEPENDS "${_exl3_const}" "${_exl3_common}"
            COMMENT "EXL3 plugin GLSL 460 SPIR-V: ${_e}.spv"
        )
        list(APPEND _exl3_spvs "${_spv}")
    endforeach()

    set(VELRI_EXL3_SPV_HEADER "${VELRI_FORMAT_GEN_DIR}/exl3_spv.h")
    string(JOIN ";" _exl3_entry_arg ${_exl3_all_entries})
    add_custom_command(
        OUTPUT "${VELRI_EXL3_SPV_HEADER}"
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_DIR=${_exl3_spv_dir}"
            "-DOUTPUT_HEADER=${VELRI_EXL3_SPV_HEADER}"
            "-DENTRY_LIST=${_exl3_entry_arg}"
            -P "${VELRI_EMBED_SPV_SCRIPT}"
        DEPENDS ${_exl3_spvs} "${VELRI_EMBED_SPV_SCRIPT}"
        COMMENT "Embedding EXL3 SPIR-V plugin shaders -> ${VELRI_EXL3_SPV_HEADER}"
        VERBATIM
    )
    set(VELRI_EXL3_HAS_SPIRV 1)
    target_include_directories(${VELRI_FORMAT_TARGET} PRIVATE "${VELRI_FORMAT_GEN_DIR}")
endif()

include(CheckCSourceCompiles)
set(_velri_exl3_msvc OFF)
if(MSVC OR CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(_velri_exl3_msvc ON)
endif()

set(VELRI_EXL3_X86_VARIANTS 0)
check_c_source_compiles("
#if !defined(__x86_64__) && !defined(_M_X64)
#error Not x86-64
#endif
int main(void) { return 0; }
" _velri_exl3_is_x86_64)
if(_velri_exl3_is_x86_64 AND (NOT DEFINED VELRI_CPU_MULTIVERSION OR VELRI_CPU_MULTIVERSION))
    set(VELRI_EXL3_X86_VARIANTS 1)
endif()

set(_velri_exl3_base_flags)
if(DEFINED VELRI_BASE_FLAGS)
    set(_velri_exl3_base_flags ${VELRI_BASE_FLAGS})
elseif(_velri_exl3_is_x86_64 AND NOT _velri_exl3_msvc AND NOT ANDROID)
    set(_velri_exl3_base_flags -march=x86-64)
endif()

target_sources(${VELRI_FORMAT_TARGET} PRIVATE
    "${VELRI_FORMAT_DIR}/exl3.c"
    "${VELRI_FORMAT_DIR}/exl3_safetensors.c"
    "${VELRI_FORMAT_DIR}/exl3_ref.c"
    "${VELRI_FORMAT_DIR}/exl3_embeddings.c"
    "${VELRI_FORMAT_DIR}/exl3_ext.c"
    ${VELRI_EXL3_SPV_HEADER}
)

# Single-source multi-ISA C23 EXL3 CPU kernels (`base`, `avx2`, `avx512`, `avx512vnni`).
function(velri_add_exl3_cpu_variant isa is_base)
    set(target velri_exl3_cpu_${isa})
    add_library(${target} OBJECT "${VELRI_FORMAT_DIR}/exl3_cpu.c")
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(${target} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${velri_generated_include_dir}")
    target_link_libraries(${target} PRIVATE VelriLib::velri)
    velri_strict_target(${target})
    target_compile_definitions(${target} PRIVATE
        VELRI_EXL3_ISA=${isa}
        VELRI_EXL3_IS_BASE=${is_base}
        VELRI_EXL3_X86_VARIANTS=${VELRI_EXL3_X86_VARIANTS}
    )
    set(flags ${ARGN})
    if(NOT _velri_exl3_msvc)
        list(APPEND flags -ffp-contract=fast -fno-math-errno)
    endif()
    target_compile_options(${target} PRIVATE ${flags})
    target_sources(${VELRI_FORMAT_TARGET} PRIVATE $<TARGET_OBJECTS:${target}>)
endfunction()

velri_add_exl3_cpu_variant(base 1 ${_velri_exl3_base_flags})
if(VELRI_EXL3_X86_VARIANTS)
    if(_velri_exl3_msvc)
        set(_exl3_avx2_flags /arch:AVX2)
        set(_exl3_avx512_flags /arch:AVX512 /clang:-mprefer-vector-width=512)
        set(_exl3_avx512vnni_flags /arch:AVX512 /clang:-mavx512vnni /clang:-mprefer-vector-width=512)
    else()
        set(_exl3_avx2_flags ${_velri_exl3_base_flags} -mavx2 -mfma -mf16c)
        set(_exl3_avx512_flags ${_velri_exl3_base_flags} -mavx2 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c -mprefer-vector-width=512)
        set(_exl3_avx512vnni_flags ${_exl3_avx512_flags} -mavx512vnni)
    endif()
    velri_add_exl3_cpu_variant(avx2 0 ${_exl3_avx2_flags})
    velri_add_exl3_cpu_variant(avx512 0 ${_exl3_avx512_flags})
    velri_add_exl3_cpu_variant(avx512vnni 0 ${_exl3_avx512vnni_flags})
endif()

target_compile_definitions(${VELRI_FORMAT_TARGET} PRIVATE
    VELRI_EXL3_HAS_SPIRV=${VELRI_EXL3_HAS_SPIRV}
    VELRI_EXL3_X86_VARIANTS=${VELRI_EXL3_X86_VARIANTS}
)
