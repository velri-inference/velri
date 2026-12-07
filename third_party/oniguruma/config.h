/* Portable configuration header for vendored Oniguruma 6.9.10 (UTF-8 + ASCII core).
 * Supports Linux, macOS, and Windows across Clang, GCC, and MSVC. */
#ifndef ONIG_VELRI_CONFIG_H
#define ONIG_VELRI_CONFIG_H

#define PACKAGE "onig"
#define PACKAGE_VERSION "6.9.10"
#define VERSION "6.9.10"

#define HAVE_STDINT_H 1
#define HAVE_INTTYPES_H 1
#define HAVE_SYS_TYPES_H 1
#define HAVE_ALLOCA 1

#if defined(__has_include)
#  if __has_include(<alloca.h>)
#    define HAVE_ALLOCA_H 1
#  endif
#  if __has_include(<unistd.h>)
#    define HAVE_UNISTD_H 1
#  endif
#  if __has_include(<sys/time.h>)
#    define HAVE_SYS_TIME_H 1
#  endif
#  if __has_include(<sys/times.h>)
#    define HAVE_SYS_TIMES_H 1
#  endif
#elif !defined(_WIN32)
#  define HAVE_ALLOCA_H 1
#  define HAVE_UNISTD_H 1
#  define HAVE_SYS_TIME_H 1
#  define HAVE_SYS_TIMES_H 1
#endif

#ifdef __SIZEOF_INT__
#  define SIZEOF_INT __SIZEOF_INT__
#else
#  define SIZEOF_INT 4
#endif

#ifdef __SIZEOF_LONG__
#  define SIZEOF_LONG __SIZEOF_LONG__
#elif defined(_WIN32)
#  define SIZEOF_LONG 4
#elif defined(__LP64__) || defined(_LP64)
#  define SIZEOF_LONG 8
#else
#  define SIZEOF_LONG 4
#endif

#ifdef __SIZEOF_LONG_LONG__
#  define SIZEOF_LONG_LONG __SIZEOF_LONG_LONG__
#else
#  define SIZEOF_LONG_LONG 8
#endif

#ifdef __SIZEOF_POINTER__
#  define SIZEOF_VOIDP __SIZEOF_POINTER__
#elif defined(_WIN64) || defined(__LP64__) || defined(_LP64) || \
      defined(__x86_64__) || defined(__aarch64__) || \
      (defined(__riscv_xlen) && __riscv_xlen == 64)
#  define SIZEOF_VOIDP 8
#else
#  define SIZEOF_VOIDP 4
#endif

/* Match upstream default & HuggingFace onig crate: LF-only line terminator. */
/* #undef USE_CRNL_AS_LINE_TERMINATOR */

#endif /* ONIG_VELRI_CONFIG_H */
