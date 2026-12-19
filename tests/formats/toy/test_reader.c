#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include "toy_format.h"
#include "velri/velri.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

static void write_malformed_toy(const char *path, uint32_t dt, uint32_t rank,
                                const uint64_t dims64[4], uint64_t rel_off, uint64_t bsz,
                                size_t payload_bytes) {
    FILE *f = fopen(path, "wb");
    CHECK(f != nullptr, "open malformed toy");
    toy_file_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = VELRI_TOY_MAGIC_0;
    hdr.magic[1] = VELRI_TOY_MAGIC_1;
    hdr.magic[2] = VELRI_TOY_MAGIC_2;
    hdr.magic[3] = VELRI_TOY_MAGIC_3;
    hdr.version = VELRI_TOY_VERSION;
    snprintf(hdr.arch_name, sizeof(hdr.arch_name), "llama");
    hdr.num_tensors = 1U;
    hdr.tensor_table_offset = sizeof(hdr);
    const char *tname = "output_norm";
    uint32_t nlen = (uint32_t)strlen(tname);
    size_t dir_sz = sizeof(nlen) + nlen + sizeof(dt) + sizeof(rank) + 4U * sizeof(uint64_t) +
                    sizeof(rel_off) + sizeof(bsz);
    hdr.data_offset = (sizeof(hdr) + dir_sz + 63ULL) & ~63ULL;
    CHECK(fwrite(&hdr, 1U, sizeof(hdr), f) == sizeof(hdr), "write bad hdr");
    CHECK(fwrite(&nlen, 1U, sizeof(nlen), f) == sizeof(nlen) &&
              fwrite(tname, 1U, nlen, f) == nlen &&
              fwrite(&dt, 1U, sizeof(dt), f) == sizeof(dt) &&
              fwrite(&rank, 1U, sizeof(rank), f) == sizeof(rank) &&
              fwrite(dims64, 1U, 4U * sizeof(uint64_t), f) == 4U * sizeof(uint64_t) &&
              fwrite(&rel_off, 1U, sizeof(rel_off), f) == sizeof(rel_off) &&
              fwrite(&bsz, 1U, sizeof(bsz), f) == sizeof(bsz),
          "write bad dir");
    size_t cur = (size_t)ftell(f);
    uint8_t zero = 0U;
    while (cur < (size_t)hdr.data_offset + payload_bytes) {
        CHECK(fwrite(&zero, 1U, 1U, f) == 1U, "pad bad toy");
        cur++;
    }
    CHECK(fclose(f) == 0, "close bad toy");
}

static void test_toy_open_hardening(const char *dir) {
    const velri_format_vtable *toy_vt = velri_format_find("toy");
    CHECK(toy_vt != nullptr, "find toy vt");
    char bpath[512];
    snprintf(bpath, sizeof(bpath), "%s/malformed.toy", dir);
    velri_format_reader *rd = nullptr;
    char err[256] = {0};

    /* 1. Zero-dimension F32 tensor rejected */
    const uint64_t d_zero[4] = {0ULL, 4ULL, 0ULL, 0ULL};
    write_malformed_toy(bpath, TOY_DTYPE_F32, 2U, d_zero, 0ULL, 0ULL, 16U);
    CHECK(toy_vt->open(bpath, &rd, err, sizeof(err)) == VELRI_RC_ERR_INVALID && rd == nullptr,
          "toy_open rejects zero-dim F32 tensor");

    /* 2. Overflowing F32 dims ((1<<32) * (1<<30) * 4 wraps to 0 on 64-bit) rejected */
    const uint64_t d_ovf[4] = {UINT64_C(1) << 32, UINT64_C(1) << 30, 0ULL, 0ULL};
    write_malformed_toy(bpath, TOY_DTYPE_F32, 2U, d_ovf, 0ULL, 0ULL, 16U);
    CHECK(toy_vt->open(bpath, &rd, err, sizeof(err)) == VELRI_RC_ERR_INVALID && rd == nullptr,
          "toy_open rejects overflowing F32 dims");

    /* 3. Unaligned F32 tensor offset rejected */
    const uint64_t d_ok[4] = {4ULL, 0ULL, 0ULL, 0ULL};
    write_malformed_toy(bpath, TOY_DTYPE_F32, 1U, d_ok, 1ULL, 16ULL, 32U);
    CHECK(toy_vt->open(bpath, &rd, err, sizeof(err)) == VELRI_RC_ERR_INVALID && rd == nullptr,
          "toy_open rejects unaligned F32 offset");

    /* 4. Overflowing Q8_ROW dims rejected */
    const uint64_t d_qovf[4] = {UINT64_C(1) << 33, UINT64_C(1) << 31, 0ULL, 0ULL};
    write_malformed_toy(bpath, TOY_DTYPE_Q8_ROW, 2U, d_qovf, 0ULL, 0ULL, 16U);
    CHECK(toy_vt->open(bpath, &rd, err, sizeof(err)) == VELRI_RC_ERR_INVALID && rd == nullptr,
          "toy_open rejects overflowing Q8_ROW dims");

    remove(bpath);
    printf("  [PASS] toy_open parser hardening (zero-dim, F32/Q8 overflow, F32 alignment)\n");
}

int main(void) {
    test_toy_open_hardening(".");
    return 0;
}
