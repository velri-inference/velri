#ifndef VELRI_OAI_JINJA_CASEMAP_H
#define VELRI_OAI_JINJA_CASEMAP_H

#include <stddef.h>
#include <stdint.h>

/*
 * Unicode case data matching Python's `str` methods (see tools/gen_jinja_casemap.py, which
 * generates oai_jinja_casemap.c from the running interpreter). Code points are Unicode scalar
 * values; anything else (surrogates, > U+10FFFF) has no flags and maps to itself.
 */
enum {
    OAI_UC_LOWER = 1U,          /* Lowercase property (`str.islower`)                      */
    OAI_UC_UPPER = 2U,          /* Uppercase property (`str.isupper`)                      */
    OAI_UC_TITLE = 4U,          /* general category Lt (titlecase digraphs)                */
    OAI_UC_CASED = 8U,          /* Cased: what `str.title` treats as a letter              */
    OAI_UC_CASE_IGNORABLE = 16U, /* Case_Ignorable: skipped by final-sigma context          */
    OAI_UC_SPACE = 32U          /* `str.isspace` / regex `\s`                              */
};

uint8_t oai_uc_flags(uint32_t cp);

/* Unconditional full case mappings (SpecialCasing without context, as `chr(cp).lower()` etc.).
 * Write 1..3 code points to `out` and return how many. */
size_t oai_uc_map_lower(uint32_t cp, uint32_t out[3]);
size_t oai_uc_map_upper(uint32_t cp, uint32_t out[3]);
size_t oai_uc_map_title(uint32_t cp, uint32_t out[3]);

#endif /* VELRI_OAI_JINJA_CASEMAP_H */
