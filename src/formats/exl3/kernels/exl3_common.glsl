#ifndef VELRI_EXL3_COMMON_GLSL
#define VELRI_EXL3_COMMON_GLSL

#include "exl3_constants.h"

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer F32RoBuf {
    float v[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32RwBuf {
    float v[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer F32CohBuf {
    float v[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer U32CohBuf {
    uint v[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U32RoBuf {
    uint v[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32RwBuf {
    uint v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer U32Vec4RoBuf {
    uvec4 v[];
};
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer U16RoBuf {
    uint16_t v[];
};
layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16RwBuf {
    uint16_t v[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer I32RoBuf {
    int v[];
};

/* Per-row residual INT8 quantization scales (16 bytes, aligned). */
struct Exl3RowQuantMeta {
    float q1;
    float q2;
    uint pad0;
    uint pad1;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer RowMetaRoBuf {
    Exl3RowQuantMeta v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) buffer RowMetaRwBuf {
    Exl3RowQuantMeta v[];
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer I32Vec2RoBuf {
    ivec2 v[];
};
layout(buffer_reference, std430, buffer_reference_align = 8) buffer I32Vec2RwBuf {
    ivec2 v[];
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer U32Vec2RoBuf {
    uvec2 v[];
};
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U32Vec2RwBuf {
    uvec2 v[];
};

struct Exl3MoeExpertMeta {
    uint64_t trellis_byte_off;
    uint k2;
    uint cb;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer MoeMetaRoBuf {
    Exl3MoeExpertMeta v[];
};

/* Branchless 64->32 funnel shift right: compiles to single SHF.R instruction on NVIDIA/AMD. */
uint exl3_fshift_r(uint b, uint a, uint shift) {
    return uint(packUint2x32(uvec2(b, a)) >> shift);
}

uint exl3_wrap(uint idx, uint words) {
    return (idx >= words) ? (idx - words) : idx;
}

float exl3_f16_bits_to_f32(uint h) {
    return unpackHalf2x16(h).x;
}

/* Decode one 16-bit trellis state under codebook `cb` into FP32. */
float exl3_decode_f32(uint state16, uint cb) {
    if (cb == uint(EXL3_CB_MUL1)) {
        uint p = state16 * EXL3_MUL1_MULT;
        uint bsum = (p & 0xFFu) + ((p >> 8u) & 0xFFu) + ((p >> 16u) & 0xFFu) + (p >> 24u);
        return float(bsum) * EXL3_MUL1_K_INV_F32 + EXL3_MUL1_UBIAS_F32;
    }
    uint p = (cb == uint(EXL3_CB_MCG)) ? (state16 * EXL3_MCG_MULT)
                                       : (state16 * EXL3_3INST_A + EXL3_3INST_B);
    p = (p & EXL3_LOP3_MASK) ^ EXL3_LOP3_XOR;
    vec2 h = unpackHalf2x16(p);
    return h.x + h.y;
}

/* Zero-SMEM 128-point normalized Walsh-Hadamard transform across one Wave32 subgroup.
 * Lane `l in 0..31` holds elements `[4*l + 0 .. 4*l + 3]` in `(v0, v1, v2, v3)`. */
void exl3_had128_warp(inout float v0, inout float v1, inout float v2, inout float v3, uint lane) {
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    for (uint step = 1u; step < 32u; step <<= 1u) {
        float p0 = subgroupShuffleXor(h0, step);
        float p1 = subgroupShuffleXor(h1, step);
        float p2 = subgroupShuffleXor(h2, step);
        float p3 = subgroupShuffleXor(h3, step);
        bool neg = (lane & step) != 0u;
        h0 = neg ? (p0 - h0) : (p0 + h0);
        h1 = neg ? (p1 - h1) : (p1 + h1);
        h2 = neg ? (p2 - h2) : (p2 + h2);
        h3 = neg ? (p3 - h3) : (p3 + h3);
    }

    v0 = h0 * EXL3_HAD128_SCALE_F32;
    v1 = h1 * EXL3_HAD128_SCALE_F32;
    v2 = h2 * EXL3_HAD128_SCALE_F32;
    v3 = h3 * EXL3_HAD128_SCALE_F32;
}

/* Pack signed int8 value `v in [-127..127]` replicated into all 4 bytes of a 32-bit int. */
int exl3_splat_i8(int v) {
    return int((uint(v) & 0xFFu) * 0x01010101u);
}

#endif /* VELRI_EXL3_COMMON_GLSL */
