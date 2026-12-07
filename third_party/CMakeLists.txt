# Vendored pure-C third-party static libraries for the Velri tokenizer.
# Built with warnings suppressed (never -Werror) and exposed via SYSTEM include
# directories so Velri's strict C23 (-Wall -Wextra -Wpedantic -Werror) targets
# remain warning-free.

set(_velri_tp_msvc_fe OFF)
if(MSVC OR CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(_velri_tp_msvc_fe ON)
endif()

# ---- Oniguruma 6.9.10 (BSD-2-Clause, pruned UTF-8 + ASCII + Unicode core) ----
add_library(velri_oniguruma STATIC
    oniguruma/regcomp.c
    oniguruma/regenc.c
    oniguruma/regerror.c
    oniguruma/regexec.c
    oniguruma/regparse.c
    oniguruma/regsyntax.c
    oniguruma/regtrav.c
    oniguruma/regversion.c
    oniguruma/st.c
    oniguruma/onig_init.c
    oniguruma/ascii.c
    oniguruma/utf8.c
    oniguruma/unicode.c
    oniguruma/unicode_unfold_key.c
    oniguruma/unicode_fold1_key.c
    oniguruma/unicode_fold2_key.c
    oniguruma/unicode_fold3_key.c
)
set_target_properties(velri_oniguruma PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS ON
    POSITION_INDEPENDENT_CODE ON
)
target_compile_definitions(velri_oniguruma PUBLIC ONIG_STATIC)
target_include_directories(velri_oniguruma SYSTEM PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/oniguruma"
)
if(_velri_tp_msvc_fe)
    target_compile_options(velri_oniguruma PRIVATE /W0)
    target_compile_definitions(velri_oniguruma PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(velri_oniguruma PRIVATE -w)
endif()

# ---- utf8proc 2.10.0 (MIT, Unicode 16.0 normalization & properties) ----
add_library(velri_utf8proc STATIC
    utf8proc/utf8proc.c
)
set_target_properties(velri_utf8proc PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_compile_definitions(velri_utf8proc PUBLIC UTF8PROC_STATIC)
target_include_directories(velri_utf8proc SYSTEM PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/utf8proc"
)
if(_velri_tp_msvc_fe)
    target_compile_options(velri_utf8proc PRIVATE /W0)
    target_compile_definitions(velri_utf8proc PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(velri_utf8proc PRIVATE -w)
endif()
