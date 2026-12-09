# `.vtq` v2 weight container format plugin build rules.
# Included automatically by the root CMakeLists.txt format auto-discovery.

# Optional `.vtq` SPIR-V compute plugin shaders (compiled via velri-lib's shared
# GLSL 460 + embed_spv helpers only when the Vulkan backend brick is enabled).
set(VELRI_VTQ_HAS_SPIRV 0)
set(VELRI_VTQ_SPV_HEADER "")
if("vulkan" IN_LIST VELRI_LIB_BACKENDS)
    velri_find_spirv_val()
    velri_find_glsl_compiler()
    set(_vtq_spv_dir "${VELRI_FORMAT_GEN_DIR}/vtq_spv")
    file(MAKE_DIRECTORY "${_vtq_spv_dir}")
    set(_vtq_comp "${VELRI_FORMAT_DIR}/kernels/vtq_trellis.comp")
    set(_vtq_moe_comp "${VELRI_FORMAT_DIR}/kernels/vtq_trellis_moe.comp")
    set(_vtq_common "${VELRI_FORMAT_DIR}/kernels/vtq_trellis_common.glsl")
    set(_vtq_const "${VELRI_FORMAT_DIR}/vtq_trellis_constants.h")
    set(_vtq_entries
        vtq_trellis_linear_f32
        vtq_trellis_linear_sg32_f32
        vtq_trellis_splitk_reduce_f32
        vtq_trellis_prefill_coopmat_f16
        vtq_trellis_gather_f32
    )
    set(_vtq_moe_entries
        vtq_trellis_moe_f32
        vtq_trellis_moe_rot_f32
        vtq_trellis_moe_decode_sg32_f32
        vtq_trellis_moe_bucket_f32
        vtq_trellis_moe_prefill_coopmat_f16
        vtq_trellis_moe_reduce_f32
    )
    set(_vtq_all_entries ${_vtq_entries} ${_vtq_moe_entries})
    set(_vtq_spvs "")
    foreach(_e IN LISTS _vtq_entries)
        set(_spv "${_vtq_spv_dir}/${_e}.spv")
        velri_add_glsl_spv_command(
            SOURCE "${_vtq_comp}"
            OUTPUT "${_spv}"
            INCLUDE_DIRS "${VELRI_FORMAT_DIR}" "${VELRI_FORMAT_DIR}/kernels"
            DEFINES "VTQ_ENTRY_${_e}=1"
            DEPENDS "${_vtq_const}" "${_vtq_common}"
            COMMENT "VTQ plugin GLSL 460 SPIR-V: ${_e}.spv"
        )
        list(APPEND _vtq_spvs "${_spv}")
    endforeach()
    foreach(_e IN LISTS _vtq_moe_entries)
        set(_spv "${_vtq_spv_dir}/${_e}.spv")
        velri_add_glsl_spv_command(
            SOURCE "${_vtq_moe_comp}"
            OUTPUT "${_spv}"
            INCLUDE_DIRS "${VELRI_FORMAT_DIR}" "${VELRI_FORMAT_DIR}/kernels"
            DEFINES "VTQ_ENTRY_${_e}=1"
            DEPENDS "${_vtq_const}" "${_vtq_common}"
            COMMENT "VTQ plugin GLSL 460 SPIR-V: ${_e}.spv"
        )
        list(APPEND _vtq_spvs "${_spv}")
    endforeach()
    set(VELRI_VTQ_SPV_HEADER "${VELRI_FORMAT_GEN_DIR}/vtq_trellis_spv.h")
    string(JOIN ";" _vtq_entry_arg ${_vtq_all_entries})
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
set(_velri_vtq_msvc OFF)
if(MSVC OR CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(_velri_vtq_msvc ON)
endif()

set(VELRI_VTQ_X86_VARIANTS 0)
check_c_source_compiles("
#if !defined(__x86_64__) && !defined(_M_X64)
#error Not x86-64
#endif
int main(void) { return 0; }
" _velri_vtq_is_x86_64)
if(_velri_vtq_is_x86_64 AND (NOT DEFINED VELRI_CPU_MULTIVERSION OR VELRI_CPU_MULTIVERSION))
    set(VELRI_VTQ_X86_VARIANTS 1)
endif()

set(_velri_vtq_base_flags)
if(DEFINED VELRI_BASE_FLAGS)
    set(_velri_vtq_base_flags ${VELRI_BASE_FLAGS})
elseif(_velri_vtq_is_x86_64 AND NOT _velri_vtq_msvc AND NOT ANDROID)
    set(_velri_vtq_base_flags -march=x86-64)
endif()

target_sources(${VELRI_FORMAT_TARGET} PRIVATE
    "${VELRI_FORMAT_DIR}/vtq.c"
    "${VELRI_FORMAT_DIR}/vtq_codec.c"
    "${VELRI_FORMAT_DIR}/vtq_disk.c"
    "${VELRI_FORMAT_DIR}/vtq_trellis_host.c"
    "${VELRI_FORMAT_DIR}/vtq_ext.c"
    ${VELRI_VTQ_SPV_HEADER}
)

# Single-source multi-ISA C23 `.vtq` Trellis CPU kernel (`base`, `avx2`, `avx512`).
function(velri_add_vtq_cpu_variant isa vec_f32 is_base)
    set(target velri_vtq_trellis_${isa})
    add_library(${target} OBJECT "${VELRI_FORMAT_DIR}/vtq_trellis_cpu.c")
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(${target} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${velri_generated_include_dir}")
    target_link_libraries(${target} PRIVATE VelriLib::velri)
    velri_strict_target(${target})
    target_compile_definitions(${target} PRIVATE
        VELRI_VTQ_ISA=${isa}
        VELRI_VTQ_VEC_F32=${vec_f32}
        VELRI_VTQ_IS_BASE=${is_base}
        VELRI_VTQ_X86_VARIANTS=${VELRI_VTQ_X86_VARIANTS}
    )
    set(flags ${ARGN})
    if(NOT _velri_vtq_msvc)
        list(APPEND flags -ffp-contract=fast -fno-math-errno)
    endif()
    target_compile_options(${target} PRIVATE ${flags})
    target_sources(${VELRI_FORMAT_TARGET} PRIVATE $<TARGET_OBJECTS:${target}>)
endfunction()

velri_add_vtq_cpu_variant(base 4 1 ${_velri_vtq_base_flags})
if(VELRI_VTQ_X86_VARIANTS)
    if(_velri_vtq_msvc)
        set(_vtq_avx2_flags /arch:AVX2)
        set(_vtq_avx512_flags /arch:AVX512 /clang:-mprefer-vector-width=512)
    else()
        set(_vtq_avx2_flags ${_velri_vtq_base_flags} -mavx2 -mfma)
        set(_vtq_avx512_flags ${_velri_vtq_base_flags} -mavx2 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mprefer-vector-width=512)
    endif()
    velri_add_vtq_cpu_variant(avx2 8 0 ${_vtq_avx2_flags})
    velri_add_vtq_cpu_variant(avx512 16 0 ${_vtq_avx512_flags})
endif()

target_compile_definitions(${VELRI_FORMAT_TARGET} PRIVATE
    VELRI_VTQ_HAS_SPIRV=${VELRI_VTQ_HAS_SPIRV}
    VELRI_VTQ_X86_VARIANTS=${VELRI_VTQ_X86_VARIANTS}
)
