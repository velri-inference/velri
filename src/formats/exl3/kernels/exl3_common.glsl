#ifndef VELRI_EXL3_COMMON_GLSL
#define VELRI_EXL3_COMMON_GLSL

#include "exl3_constants.h"

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer F32RoBuf {
    float v[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32RwBuf {
    float v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer F32Vec4RoBuf {
    vec4 v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) buffer F32Vec4RwBuf {
    vec4 v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) coherent buffer F32Vec4CohBuf {
    vec4 v[];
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
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U32Vec4RwBuf {
    uvec4 v[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer I32RoBuf {
    int v[];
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

    [[unroll]] for (uint step = 1u; step < 32u; step <<= 1u) {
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

/* ============================================================================
 * Tail-biting K-bit trellis window extraction (shared codec core, all rates).
 *
 * A 16x16 tile is a circular MSB-first bitstream of `256 * k2 / 2` bits
 * (`4 * k2` uint32 words, `k2 = 2 * K` in {2..8, 10, 12, 14, 16}). Trellis state
 * `t in 0..255` is the 16-bit window ending at bit `exl3_window_end(t, k2)`
 * (mod `128 * k2`). Pairs of states share `k2` bits, so the same formula covers
 * integer and half-integer (`k2` odd) rates.
 * ============================================================================ */
uint exl3_window_end(uint t, uint k2) {
    return (t >> 1u) * k2 + (((t & 1u) != 0u) ? k2 : (k2 >> 1u));
}

/* Register-resident 16-state unpack plan for one Wave32 lane.
 *
 * A subgroup holds two horizontally adjacent tiles (`8 * k2` contiguous words) as one
 * `uvec4` per lane: lane `L` owns words `[4L, 4L + 4)`, lanes `>= 2 * k2` hold zeros.
 * Lane `L` decodes the 16 consecutive states `16 * (L & 15) .. + 15` of tile `L >> 4`
 * from a 5-word (160-bit) window gathered with two `uvec4` shuffles: the window spans
 * `8 * k2 - k2 / 2 + 16 <= 136` bits starting `shift <= 31` bits into its first word. */
struct Exl3Win16Plan {
    uint src_a; /* Lane holding the window's first word */
    uint src_b; /* Lane holding the next 4 words (tail-biting wrap for the tile's lane 0) */
    uint rot;   /* Component of the first word inside `src_a`'s uvec4 */
    uint shift; /* Bit offset of the window start inside its first word */
};

Exl3Win16Plan exl3_win16_plan(uint lane, uint k2) {
    uint q = lane & 15u;
    uint tile = lane >> 4u;
    uint start = (q == 0u) ? (128u * k2 + (k2 >> 1u) - 16u) : (8u * q * k2 + (k2 >> 1u) - 16u);
    uint w0 = tile * 4u * k2 + (start >> 5u);
    Exl3Win16Plan p;
    p.src_a = w0 >> 2u;
    p.rot = w0 & 3u;
    p.shift = start & 31u;
    p.src_b = (q == 0u) ? (tile * k2) : ((p.src_a + 1u) & 31u);
    return p;
}

uint exl3_win16_plan_packed(uint lane, uint k2) {
    uint q = lane & 15u;
    uint tile = lane >> 4u;
    uint start = (q == 0u) ? (128u * k2 + (k2 >> 1u) - 16u) : (8u * q * k2 + (k2 >> 1u) - 16u);
    uint w0 = tile * 4u * k2 + (start >> 5u);
    uint src_a = w0 >> 2u;
    uint rot = w0 & 3u;
    uint shift = start & 31u;
    uint src_b = (q == 0u) ? (tile * k2) : ((src_a + 1u) & 31u);
    return src_a | (src_b << 5u) | (rot << 10u) | (shift << 12u);
}

/* Gather the lane's window and left-align it: bit 0 of the window is the MSB of `x0`.
 * Branchless vector `mix()` emits pure `OpSelect` with zero CFG basic-block splits. */
void exl3_win16_gather(uvec4 r, Exl3Win16Plan p, out uint x0, out uint x1, out uint x2,
                       out uint x3, out uint x4) {
    uvec4 a = subgroupShuffle(r, p.src_a);
    uvec4 b = subgroupShuffle(r, p.src_b);
    bool h2 = (p.rot & 2u) != 0u;
    bool h1 = (p.rot & 1u) != 0u;
    uvec4 c0123 = mix(a, uvec4(a.zw, b.xy), bvec4(h2));
    uvec2 c45 = mix(b.xy, b.zw, bvec2(h2));
    uvec4 w0123 = mix(c0123, uvec4(c0123.yzw, c45.x), bvec4(h1));
    uint w4 = mix(c45.x, c45.y, h1);
    uint rs = 32u - p.shift;
    x0 = exl3_fshift_r(w0123.y, w0123.x, rs);
    x1 = exl3_fshift_r(w0123.z, w0123.y, rs);
    x2 = exl3_fshift_r(w0123.w, w0123.z, rs);
    x3 = exl3_fshift_r(w4, w0123.w, rs);
    x4 = w4 << p.shift;
}

/* 32-bit chunk of the aligned window ending at window bit `e` (`17 <= e <= 160`). */
uint exl3_win_chunk(uint x0, uint x1, uint x2, uint x3, uint x4, uint e) {
    uint j = (e - 1u) >> 5u;
    uint sh = 32u * (j + 1u) - e;
    uint lo = (j == 0u) ? x0 : (j == 1u) ? x1 : (j == 2u) ? x2 : (j == 3u) ? x3 : x4;
    if (j == 0u) {
        return lo >> sh;
    }
    uint hi = (j == 1u) ? x0 : (j == 2u) ? x1 : (j == 3u) ? x2 : x3;
    return exl3_fshift_r(lo, hi, sh);
}

/* States `2p` (`.x`) and `2p + 1` (`.y`) of the lane's 16-state run (window-relative ends
 * `16 + p * k2` and `16 + p * k2 + k2 - k2 / 2`). Uses plain 32-bit shift whenever all
 * `16 + d` bits lie inside a single 32-bit word. */
uvec2 exl3_win16_pair(uint x0, uint x1, uint x2, uint x3, uint x4, uint p, uint k2) {
    uint d = k2 - (k2 >> 1u);
    uint e = 16u + p * k2 + d;
    uint j = (e - 1u) >> 5u;
    uint sh = 32u * (j + 1u) - e;
    uint lo = (j == 0u) ? x0 : (j == 1u) ? x1 : (j == 2u) ? x2 : (j == 3u) ? x3 : x4;
    uint v;
    if (e >= 32u * j + 16u + d) {
        v = lo >> sh;
    } else {
        uint hi = (j == 1u) ? x0 : (j == 2u) ? x1 : (j == 3u) ? x2 : x3;
        v = exl3_fshift_r(lo, hi, sh);
    }
    return uvec2((v >> d) & 0xFFFFu, v & 0xFFFFu);
}

/* All 16 states: `s0 = states 0..3`, `s1 = 4..7`, `s2 = 8..11`, `s3 = 12..15`.
 * Specializes `k2 = 6, 7, 8, 14` with shared cross-word funnel shifts and 1-cycle shift+mask. */
void exl3_win16_states(uint x0, uint x1, uint x2, uint x3, uint x4, uint k2, out uvec4 s0,
                       out uvec4 s1, out uvec4 s2, out uvec4 s3) {
    if (k2 == 6u) {
        uint v0 = x0 >> 13u;
        uint v1 = x0 >> 7u;
        uint v2 = x0 >> 1u;
        uint mid = exl3_fshift_r(x1, x0, 15u);
        uint v3 = mid >> 12u;
        uint v4 = mid >> 6u;
        uint v5 = mid;
        uint v6 = x1 >> 9u;
        uint v7 = x1 >> 3u;
        s0 = uvec4(x0 >> 16u, v0 & 0xFFFFu, (v1 >> 3u) & 0xFFFFu, v1 & 0xFFFFu);
        s1 = uvec4((v2 >> 3u) & 0xFFFFu, v2 & 0xFFFFu, (v3 >> 3u) & 0xFFFFu, v3 & 0xFFFFu);
        s2 = uvec4((v4 >> 3u) & 0xFFFFu, v4 & 0xFFFFu, (v5 >> 3u) & 0xFFFFu, v5 & 0xFFFFu);
        s3 = uvec4((v6 >> 3u) & 0xFFFFu, v6 & 0xFFFFu, (v7 >> 3u) & 0xFFFFu, v7 & 0xFFFFu);
        return;
    }
    if (k2 == 7u) {
        uint v0 = x0 >> 12u;
        uint v1 = x0 >> 5u;
        uint mid1 = exl3_fshift_r(x1, x0, 23u);
        uint v2 = mid1 >> 7u;
        uint v3 = mid1;
        uint v4 = exl3_fshift_r(x1, x0, 16u);
        uint v5 = x1 >> 9u;
        uint v6 = x1 >> 2u;
        uint v7 = exl3_fshift_r(x2, x1, 27u);
        s0 = uvec4(x0 >> 16u, v0 & 0xFFFFu, (v1 >> 4u) & 0xFFFFu, v1 & 0xFFFFu);
        s1 = uvec4((v2 >> 4u) & 0xFFFFu, v2 & 0xFFFFu, (v3 >> 4u) & 0xFFFFu, v3 & 0xFFFFu);
        s2 = uvec4((v4 >> 4u) & 0xFFFFu, v4 & 0xFFFFu, (v5 >> 4u) & 0xFFFFu, v5 & 0xFFFFu);
        s3 = uvec4((v6 >> 4u) & 0xFFFFu, v6 & 0xFFFFu, (v7 >> 4u) & 0xFFFFu, v7 & 0xFFFFu);
        return;
    }
    if (k2 == 8u) {
        uint v0 = x0 >> 12u;
        uint v1 = x0 >> 4u;
        uint mid1 = exl3_fshift_r(x1, x0, 20u);
        uint v2 = mid1 >> 8u;
        uint v3 = mid1;
        uint v4 = x1 >> 12u;
        uint v5 = x1 >> 4u;
        uint mid2 = exl3_fshift_r(x2, x1, 20u);
        uint v6 = mid2 >> 8u;
        uint v7 = mid2;
        s0 = uvec4(x0 >> 16u, v0 & 0xFFFFu, (v1 >> 4u) & 0xFFFFu, v1 & 0xFFFFu);
        s1 = uvec4((v2 >> 4u) & 0xFFFFu, v2 & 0xFFFFu, (v3 >> 4u) & 0xFFFFu, v3 & 0xFFFFu);
        s2 = uvec4(x1 >> 16u, v4 & 0xFFFFu, (v5 >> 4u) & 0xFFFFu, v5 & 0xFFFFu);
        s3 = uvec4((v6 >> 4u) & 0xFFFFu, v6 & 0xFFFFu, (v7 >> 4u) & 0xFFFFu, v7 & 0xFFFFu);
        return;
    }
    if (k2 == 14u) {
        uint v0 = x0 >> 9u;
        uint v1 = exl3_fshift_r(x1, x0, 27u);
        uint v2 = exl3_fshift_r(x1, x0, 13u);
        uint v3 = exl3_fshift_r(x2, x1, 31u);
        uint v4 = exl3_fshift_r(x2, x1, 17u);
        uint v5 = x2 >> 3u;
        uint v6 = exl3_fshift_r(x3, x2, 21u);
        uint v7 = x3 >> 7u;
        s0 = uvec4(x0 >> 16u, v0 & 0xFFFFu, (v1 >> 7u) & 0xFFFFu, v1 & 0xFFFFu);
        s1 = uvec4((v2 >> 7u) & 0xFFFFu, v2 & 0xFFFFu, (v3 >> 7u) & 0xFFFFu, v3 & 0xFFFFu);
        s2 = uvec4((v4 >> 7u) & 0xFFFFu, v4 & 0xFFFFu, (v5 >> 7u) & 0xFFFFu, v5 & 0xFFFFu);
        s3 = uvec4((v6 >> 7u) & 0xFFFFu, v6 & 0xFFFFu, (v7 >> 7u) & 0xFFFFu, v7 & 0xFFFFu);
        return;
    }
    s0 = uvec4(exl3_win16_pair(x0, x1, x2, x3, x4, 0u, k2), exl3_win16_pair(x0, x1, x2, x3, x4, 1u, k2));
    s1 = uvec4(exl3_win16_pair(x0, x1, x2, x3, x4, 2u, k2), exl3_win16_pair(x0, x1, x2, x3, x4, 3u, k2));
    s2 = uvec4(exl3_win16_pair(x0, x1, x2, x3, x4, 4u, k2), exl3_win16_pair(x0, x1, x2, x3, x4, 5u, k2));
    s3 = uvec4(exl3_win16_pair(x0, x1, x2, x3, x4, 6u, k2), exl3_win16_pair(x0, x1, x2, x3, x4, 7u, k2));
}

/* Gather + unpack from a 1-VGPR packed plan (`exl3_win16_plan_packed`) to save 3 VGPRs. */
void exl3_win16_gather_packed(uvec4 r, uint wp, out uint x0, out uint x1, out uint x2,
                              out uint x3, out uint x4) {
    Exl3Win16Plan p;
    p.src_a = wp & 31u;
    p.src_b = (wp >> 5u) & 31u;
    p.rot = (wp >> 10u) & 3u;
    p.shift = wp >> 12u;
    exl3_win16_gather(r, p, x0, x1, x2, x3, x4);
}

/* Fused gather + state extraction: avoids unused word selects, dead `r.zw` shuffles (`k2 <= 8`),
 * and unused funnel shifts for `k2 <= 14`. */
void exl3_win16_unpack(uvec4 r, Exl3Win16Plan p, uint k2, out uvec4 s0, out uvec4 s1,
                       out uvec4 s2, out uvec4 s3) {
    uvec4 a = subgroupShuffle(r, p.src_a);
    bool h2 = (p.rot & 2u) != 0u;
    bool h1 = (p.rot & 1u) != 0u;
    uint rs = 32u - p.shift;
    if (k2 == 6u) {
        uvec2 b_lo = subgroupShuffle(r.xy, p.src_b);
        uvec4 c0123 = mix(a, uvec4(a.zw, b_lo), bvec4(h2));
        uvec3 w012 = mix(c0123.xyz, c0123.yzw, bvec3(h1));
        uint x0 = exl3_fshift_r(w012.y, w012.x, rs);
        uint x1 = exl3_fshift_r(w012.z, w012.y, rs);
        exl3_win16_states(x0, x1, 0u, 0u, 0u, 6u, s0, s1, s2, s3);
        return;
    }
    if (k2 == 7u || k2 == 8u) {
        uvec2 b_xy = subgroupShuffle(r.xy, p.src_b);
        uint b_z = subgroupShuffle(r.z, p.src_b);
        uvec4 c0123 = mix(a, uvec4(a.zw, b_xy), bvec4(h2));
        uint c4 = mix(b_xy.x, b_z, h2);
        uvec4 w0123 = mix(c0123, uvec4(c0123.yzw, c4), bvec4(h1));
        uint x0 = exl3_fshift_r(w0123.y, w0123.x, rs);
        uint x1 = exl3_fshift_r(w0123.z, w0123.y, rs);
        uint x2 = exl3_fshift_r(w0123.w, w0123.z, rs);
        exl3_win16_states(x0, x1, x2, 0u, 0u, k2, s0, s1, s2, s3);
        return;
    }
    uvec4 b = subgroupShuffle(r, p.src_b);
    uvec4 c0123 = mix(a, uvec4(a.zw, b.xy), bvec4(h2));
    uvec2 c45 = mix(b.xy, b.zw, bvec2(h2));
    uvec4 w0123 = mix(c0123, uvec4(c0123.yzw, c45.x), bvec4(h1));
    uint w4 = mix(c45.x, c45.y, h1);
    uint x0 = exl3_fshift_r(w0123.y, w0123.x, rs);
    uint x1 = exl3_fshift_r(w0123.z, w0123.y, rs);
    uint x2 = exl3_fshift_r(w0123.w, w0123.z, rs);
    uint x3 = exl3_fshift_r(w4, w0123.w, rs);
    uint x4 = (k2 == 14u) ? 0u : (w4 << p.shift);
    exl3_win16_states(x0, x1, x2, x3, x4, k2, s0, s1, s2, s3);
}

/* Rate-specialized state extraction without duplicating outer CoopMat loops or accumulators. */
void exl3_win16_states_switch(uint x0, uint x1, uint x2, uint x3, uint x4, uint k2, out uvec4 s0,
                              out uvec4 s1, out uvec4 s2, out uvec4 s3) {
    switch (k2) {
    case 6u:  exl3_win16_states(x0, x1, x2, x3, x4, 6u,  s0, s1, s2, s3); break;
    case 7u:  exl3_win16_states(x0, x1, x2, x3, x4, 7u,  s0, s1, s2, s3); break;
    case 8u:  exl3_win16_states(x0, x1, x2, x3, x4, 8u,  s0, s1, s2, s3); break;
    case 14u: exl3_win16_states(x0, x1, x2, x3, x4, 14u, s0, s1, s2, s3); break;
    default: {
        [[dont_unroll]] for (uint q = 0u; q < 4u; ++q) {
            uvec4 sq = uvec4(exl3_win16_pair(x0, x1, x2, x3, x4, 2u * q, k2),
                             exl3_win16_pair(x0, x1, x2, x3, x4, 2u * q + 1u, k2));
            if (q == 0u) s0 = sq;
            else if (q == 1u) s1 = sq;
            else if (q == 2u) s2 = sq;
            else s3 = sq;
        }
        break;
    }
    }
}

/* Tensor-core lane permutation of the 16 states of lane `L` (two 8-state groups `g`):
 *   state `8g + j` -> row `4 * (L & 1) + 2g + (j & 1) + ((j & 2) << 2)`,
 *                     col `(L & 15) / 2 + ((j & 4) << 1)` of tile `L >> 4`.
 * Single-pass 15-bit signed symmetric quantization (`[-32767, 32767]`):
 * Strictly higher precision than 2-pass residual INT8 (32767 vs 32258), half the SMEM (2 KiB),
 * zero `I2F` in the inner loop, and mathematically overflow-free (`64 * 1020 * 32767 < INT32_MAX`). */
#if defined(EXL3_USE_INT_DOT)
void exl3_quant_block_i15(vec4 v, uint lane, out ivec4 xq, out float q, out float bias_k) {
    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    exl3_had128_warp(v0, v1, v2, v3, lane);
    float amax = subgroupMax(max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
    q = 0.0;
    xq = ivec4(0);
    if (amax > 1e-30) {
        q = amax * (1.0 / 32767.0);
        float inv = 32767.0 / amax;
        xq.x = clamp(int(roundEven(v0 * inv)), -32767, 32767);
        xq.y = clamp(int(roundEven(v1 * inv)), -32767, 32767);
        xq.z = clamp(int(roundEven(v2 * inv)), -32767, 32767);
        xq.w = clamp(int(roundEven(v3 * inv)), -32767, 32767);
    }
    int sum_q = subgroupAdd((xq.x + xq.y) + (xq.z + xq.w));
    bias_k = (EXL3_MUL1_UBIAS_F32 * q) * float(sum_q);
}

void exl3_mul1_dot2_i15(uvec2 sp, int x0, int x1, inout int acc) {
    uvec2 pq = sp * EXL3_MUL1_MULT;
    acc += int(dotPacked4x8EXT(pq.x, 0x01010101u)) * x0;
    acc += int(dotPacked4x8EXT(pq.y, 0x01010101u)) * x1;
}

void exl3_mul1_dot16_i15(uvec4 s0, uvec4 s1, uvec4 s2, uvec4 s3, ivec4 xa0, ivec4 xa8,
                         inout int a_c0, inout int a_c1) {
    uvec4 p0 = s0 * EXL3_MUL1_MULT;
    a_c0 += int(dotPacked4x8EXT(p0.x, 0x01010101u)) * xa0.x;
    a_c0 += int(dotPacked4x8EXT(p0.y, 0x01010101u)) * xa0.y;
    a_c0 += int(dotPacked4x8EXT(p0.z, 0x01010101u)) * xa8.x;
    a_c0 += int(dotPacked4x8EXT(p0.w, 0x01010101u)) * xa8.y;
    uvec4 p1 = s1 * EXL3_MUL1_MULT;
    a_c1 += int(dotPacked4x8EXT(p1.x, 0x01010101u)) * xa0.x;
    a_c1 += int(dotPacked4x8EXT(p1.y, 0x01010101u)) * xa0.y;
    a_c1 += int(dotPacked4x8EXT(p1.z, 0x01010101u)) * xa8.x;
    a_c1 += int(dotPacked4x8EXT(p1.w, 0x01010101u)) * xa8.y;
    uvec4 p2 = s2 * EXL3_MUL1_MULT;
    a_c0 += int(dotPacked4x8EXT(p2.x, 0x01010101u)) * xa0.z;
    a_c0 += int(dotPacked4x8EXT(p2.y, 0x01010101u)) * xa0.w;
    a_c0 += int(dotPacked4x8EXT(p2.z, 0x01010101u)) * xa8.z;
    a_c0 += int(dotPacked4x8EXT(p2.w, 0x01010101u)) * xa8.w;
    uvec4 p3 = s3 * EXL3_MUL1_MULT;
    a_c1 += int(dotPacked4x8EXT(p3.x, 0x01010101u)) * xa0.z;
    a_c1 += int(dotPacked4x8EXT(p3.y, 0x01010101u)) * xa0.w;
    a_c1 += int(dotPacked4x8EXT(p3.z, 0x01010101u)) * xa8.z;
    a_c1 += int(dotPacked4x8EXT(p3.w, 0x01010101u)) * xa8.w;
}

#endif

float exl3_act_f32(float x, uint flags) {
    if ((flags & EXL3_FLAG_ACT_SILU_GATED) != 0u) {
        return (x < -87.0) ? 0.0 : (x / (1.0 + exp(-x)));
    }
    if (x <= -10.5) return 0.0;
    if (x >= 10.5) return x;
    float x3 = x * x * x;
    float u = 0.7978845608 * fma(0.044715, x3, x);
    return 0.5 * x * (1.0 + tanh(u));
}

vec4 exl3_act_vec4(vec4 v, uint flags) {
    return vec4(exl3_act_f32(v.x, flags), exl3_act_f32(v.y, flags),
                exl3_act_f32(v.z, flags), exl3_act_f32(v.w, flags));
}

/* MoE output-slab mapping.
 * - Normal (`!FUSED_GU`): `E` slabs of width `out_dim`.
 * - Synthesized (`FUSED_GU`): `2E` slabs of width `out_dim / 2`. */
struct Exl3MoeSlab {
    uint e;       /* Slab index into meta / suh / svh stacks */
    uint n0;      /* First column inside the slab (trellis tile column / svh offset) */
    uint width;   /* Slab width (trellis `tiles_n * 16`, svh stride) */
    uint stack_e; /* Number of slabs in the stacks */
};

Exl3MoeSlab exl3_moe_slab(uint eid, uint nb, uint num_experts, uint out_dim, uint flags) {
    Exl3MoeSlab s;
    if ((flags & EXL3_FLAG_FUSED_GU) != 0u) {
        uint half_w = out_dim >> 1u;
        uint nbs = half_w >> 7u;
        uint g = (nb >= nbs) ? 1u : 0u;
        s.e = eid + g * num_experts;
        s.n0 = (nb - g * nbs) * 128u;
        s.width = half_w;
        s.stack_e = 2u * num_experts;
    } else {
        s.e = eid;
        s.n0 = nb * 128u;
        s.width = out_dim;
        s.stack_e = num_experts;
    }
    return s;
}

#endif /* VELRI_EXL3_COMMON_GLSL */
