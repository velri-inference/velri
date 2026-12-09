/*
 * Shared GLSL 460 compute helpers for standalone `.vtq` Trellis 16x256 kernels
 * (`vtq_trellis.comp` and `vtq_trellis_moe.comp`).
 * Zero includes from `velri-lib` internals; depends only on `vtq_trellis_constants.h`.
 */

#include "vtq_trellis_constants.h"

const uint kVtqSuperRows = VTQ_TRELLIS_SUPER_ROWS_VAL;
const uint kVtqTileCols = VTQ_TRELLIS_TILE_COLS_VAL;
const uint kVtqCodecStride = VTQ_TRELLIS_CODEC_STRIDE_VAL;

const uint kVtqFracPlain = VTQ_TRELLIS_FRAC_PLAIN_VAL;
const uint kVtqFracGosset84 = VTQ_TRELLIS_FRAC_GOSSET84_VAL;
const uint kVtqFracD4 = VTQ_TRELLIS_FRAC_D4_VAL;
const uint kVtqFracD4Eq = VTQ_TRELLIS_FRAC_D4_EQ_VAL;

const uint kVtqULsbOnly = VTQ_TRELLIS_U_LSB_ONLY_VAL;
const uint kVtqUEo1 = VTQ_TRELLIS_U_EO1_VAL;
const uint kVtqUEoU2 = VTQ_TRELLIS_U_EO_U2_VAL;
const uint kVtqUEoU2Eo = VTQ_TRELLIS_U_EO_U2_EO_VAL;
const uint kVtqUEoU4 = VTQ_TRELLIS_U_EO_U4_VAL;
const uint kVtqUGeneralEoLsb = VTQ_TRELLIS_U_GENERAL_EO_LSB_VAL;

const uint kVtqCbS8_32 = VTQ_TRELLIS_CB_S8_32_VAL;
const uint kVtqCbU8 = VTQ_TRELLIS_CB_U8_VAL;
const uint kVtqCbAt2_16_16 = VTQ_TRELLIS_CB_AT2_16_16_VAL;
const uint kVtqCbAt2z_32_32 = VTQ_TRELLIS_CB_AT2Z_32_32_VAL;

layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer PtrU8RO { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer PtrU32RO { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer PtrU32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer PtrI32RO { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer PtrF32RO { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer PtrF32 { float v[]; };
#if defined(VTQ_NEED_VEC4_BDA)
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer PtrU32v2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer PtrF32v4RO { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PtrF32v4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer PtrU32v4RO { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PtrU32v4 { uvec4 v[]; };
#endif

uint vtq_read_u32_le(uint64_t p, uint off) {
    PtrU8RO b = PtrU8RO(p + uint64_t(off));
    return uint(b.v[0]) | (uint(b.v[1]) << 8u) |
           (uint(b.v[2]) << 16u) | (uint(b.v[3]) << 24u);
}

uint64_t vtq_read_u64_le(uint64_t p, uint off) {
    uint lo = vtq_read_u32_le(p, off);
    uint hi = vtq_read_u32_le(p, off + 4u);
    return uint64_t(lo) | (uint64_t(hi) << 32ul);
}

float vtq_read_f16_or_f32(uint64_t base, uint idx, bool is_f16) {
    if (is_f16) {
        PtrU8RO b = PtrU8RO(base + uint64_t(idx) * 2ul);
        uint bits = uint(b.v[0]) | (uint(b.v[1]) << 8u);
        return unpackHalf2x16(bits).x;
    }
    PtrU8RO b = PtrU8RO(base + uint64_t(idx) * 4ul);
    uint bits = uint(b.v[0]) | (uint(b.v[1]) << 8u) |
                (uint(b.v[2]) << 16u) | (uint(b.v[3]) << 24u);
    return uintBitsToFloat(bits);
}

uint vtq_ham_cw8(uint nib) {
    return ((nib & 1u) * 0xFFu) ^ (((nib >> 1u) & 1u) * 0xF0u) ^
           (((nib >> 2u) & 1u) * 0xCCu) ^ (((nib >> 3u) & 1u) * 0xAAu);
}

/* Register-only Galois-1024 label (0 B SMEM). */
uint vtq_galois_label(uint st, uint nl) {
    uint lb = (st & 1u) | ((uint(bitCount(st & 0x2CEu)) & 1u) << 1u);
    if (nl == 16u) {
        lb |= ((((st >> 4u) ^ (st >> 6u)) & 1u) << 2u) |
              ((uint(bitCount(st & 0x3B6u)) & 1u) << 3u);
    } else if (nl == 8u) {
        lb |= ((uint(bitCount(st & 0x39Cu)) & 1u) << 2u);
    }
    return lb;
}

/* Bit-parallel 9-XOR SWAR Galois-1024 for nl==16 (all 16 positions at once, 0 bitCount, 0 SMEM). */
void vtq_galois_swar16_nl16(uint bits25, out uint lb0, out uint lb1, out uint lb2, out uint lb3) {
    uint b12 = (bits25 >> 1u) ^ (bits25 >> 2u);
    uint b79 = (bits25 >> 7u) ^ (bits25 >> 9u);
    uint b_com = b12 ^ b79;
    lb0 = bits25;
    lb1 = b_com ^ (bits25 >> 3u) ^ (bits25 >> 6u);
    lb2 = (bits25 >> 4u) ^ (bits25 >> 6u);
    lb3 = b_com ^ (bits25 >> 4u) ^ (bits25 >> 5u) ^ (bits25 >> 8u);
}

/* Unified fast-mode IDs covering ALL 20 `nl==16` VTQ format codes (100% uvec4 + SWAR). */
const uint kVtqFastNone    = 0u;
const uint kVtqFastK3Plain = 1u; /* VTQ_300 (code 31): k=3, GENERAL_EO_LSB, PLAIN */
const uint kVtqFastK3Frac  = 2u; /* VTQ_225/250/275:   k=3, GENERAL_EO_LSB, GOSSET84/D4/D4_EQ */
const uint kVtqFastK4Frac  = 3u; /* VTQ_325/350/375:   k=4, GENERAL_EO_LSB, GOSSET84/D4/D4_EQ */
const uint kVtqFastK4U2    = 4u; /* VTQ_400 (code 40): k=4, EO_U2, PLAIN */
const uint kVtqFastK5Frac  = 5u; /* VTQ_425/450/475:   k=5, GENERAL_EO_LSB, GOSSET84/D4/D4_EQ */
const uint kVtqFastK5U2Eo  = 6u; /* VTQ_500 (code 51): k=5, EO_U2_EO, PLAIN */
const uint kVtqFastK6Frac  = 7u; /* VTQ_550/575:       k=6, GENERAL_EO_LSB, GOSSET84/D4/D4_EQ */
const uint kVtqFastK6U4    = 8u; /* VTQ_600 (code 60): k=6, EO_U4, PLAIN */
const uint kVtqFastK2Frac  = 9u; /* VTQ_150/175:       k=2, LSB_ONLY, GOSSET84/D4/D4_EQ */
const uint kVtqFastK2Plain = 10u;/* VTQ_200 (code 20): k=2, EO1, PLAIN */

uint vtq_classify_fast_mode(uint k_bits, uint frac_kind, uint nl, uint h_bits, uint u_layout) {
    if (nl != 16u || h_bits < 1u || h_bits > 3u) return kVtqFastNone;
    if (u_layout == kVtqUGeneralEoLsb) {
        if (k_bits == 3u) return (frac_kind == kVtqFracPlain) ? kVtqFastK3Plain : kVtqFastK3Frac;
        if (k_bits == 4u && frac_kind != kVtqFracPlain) return kVtqFastK4Frac;
        if (k_bits == 5u && frac_kind != kVtqFracPlain) return kVtqFastK5Frac;
        if (k_bits == 6u && frac_kind != kVtqFracPlain) return kVtqFastK6Frac;
        return kVtqFastNone;
    }
    if (u_layout == kVtqUEoU2 && k_bits == 4u) return kVtqFastK4U2;
    if (u_layout == kVtqUEoU2Eo && k_bits == 5u) return kVtqFastK5U2Eo;
    if (u_layout == kVtqUEoU4 && k_bits == 6u) return kVtqFastK6U4;
    if (u_layout == kVtqULsbOnly && k_bits == 2u && frac_kind != kVtqFracPlain) return kVtqFastK2Frac;
    if (u_layout == kVtqUEo1 && k_bits == 2u) return kVtqFastK2Plain;
    return kVtqFastNone;
}

/* Aligned 32-bit gain-index header reader for h_bits in {1, 2, 3} (st and hdr_off are 16B-aligned). */
uint vtq_read_hdr_g_idx_u32(uint64_t st, uint hdr_off, uint h_bits, uint g, uint r) {
    if (h_bits == 2u) {
        uint h32 = PtrU32RO(st + uint64_t(hdr_off + (g << 2u))).v[0];
        return ((h32 >> r) & 1u) | (((h32 >> (16u + r)) & 1u) << 1u);
    }
    if (h_bits == 1u) {
        uint h32 = PtrU32RO(st + uint64_t(hdr_off + ((g & 14u) << 1u))).v[0];
        return (h32 >> (((g & 1u) << 4u) + r)) & 1u;
    }
    /* h_bits == 3u (6 B/group, 96 B total; strictly 4-byte aligned loads). */
    uint pos = hdr_off + g * 6u;
    uint off0 = pos & ~3u;
    uint w0 = PtrU32RO(st + uint64_t(off0)).v[0];
    uint w1 = PtrU32RO(st + uint64_t(off0 + 4u)).v[0];
    if ((pos & 2u) == 0u) {
        return ((w0 >> r) & 1u) | (((w0 >> (16u + r)) & 1u) << 1u) | (((w1 >> r) & 1u) << 2u);
    }
    return ((w0 >> (16u + r)) & 1u) | (((w1 >> r) & 1u) << 1u) | (((w1 >> (16u + r)) & 1u) << 2u);
}

/* SWAR 4-weight byte-packed LUT index builders covering ALL nl==16 formats (k=2..6). */
uint vtq_swar_idx4_k2(uint lb0, uint lb1, uint lb2, uint lb3, uint lsb16, uint sh0) {
    return (((((lsb16 >> sh0) & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u) |
           (((((lb0 >> sh0) & 0xFu) * 0x08040201u) >> 2u) & 0x02020202u) |
           (((((lb1 >> sh0) & 0xFu) * 0x08040201u) >> 1u) & 0x04040404u) |
           ((((lb2 >> sh0) & 0xFu) * 0x08040201u) & 0x08080808u) |
           ((((lb3 >> sh0) & 0xFu) * 0x10080402u) & 0x10101010u);
}

uint vtq_swar_idx4_k2_plain(uint lb0, uint lb1, uint lb2, uint lb3, uint w_e0, uint p, uint sh0) {
    return ((w_e0 >> p) & 0x01010101u) |
           (((((lb0 >> sh0) & 0xFu) * 0x08040201u) >> 2u) & 0x02020202u) |
           (((((lb1 >> sh0) & 0xFu) * 0x08040201u) >> 1u) & 0x04040404u) |
           ((((lb2 >> sh0) & 0xFu) * 0x08040201u) & 0x08080808u) |
           ((((lb3 >> sh0) & 0xFu) * 0x10080402u) & 0x10101010u);
}

uint vtq_swar_idx4_k3_plain(uint lb0, uint lb1, uint lb2, uint lb3,
                            uint w_e1, uint w_e0, uint p, uint sh0) {
    uint idx4 = ((w_e0 >> p) & 0x01010101u) | (((w_e1 >> p) & 0x01010101u) << 1u);
    idx4 |= (((((lb0 >> sh0) & 0xFu) * 0x08040201u) >> 1u) & 0x04040404u) |
            ((((lb1 >> sh0) & 0xFu) * 0x08040201u) & 0x08080808u) |
            ((((lb2 >> sh0) & 0xFu) * 0x10080402u) & 0x10101010u) |
            ((((lb3 >> sh0) & 0xFu) * 0x20100804u) & 0x20202020u);
    return idx4;
}

uint vtq_swar_idx4_k3(uint lb0, uint lb1, uint lb2, uint lb3, uint lsb16,
                      uint w_e1, uint p, uint sh0) {
    uint idx4 = ((((lsb16 >> sh0) & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u;
    idx4 |= (((w_e1 >> p) & 0x01010101u) << 1u);
    idx4 |= (((((lb0 >> sh0) & 0xFu) * 0x08040201u) >> 1u) & 0x04040404u) |
            ((((lb1 >> sh0) & 0xFu) * 0x08040201u) & 0x08080808u) |
            ((((lb2 >> sh0) & 0xFu) * 0x10080402u) & 0x10101010u) |
            ((((lb3 >> sh0) & 0xFu) * 0x20100804u) & 0x20202020u);
    return idx4;
}

uint vtq_swar_idx4_k4(uint lb0, uint lb1, uint lb2, uint lb3, uint lsb16,
                      uint w_e2, uint w_e1, uint p, uint sh0) {
    uint idx4 = ((((lsb16 >> sh0) & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u;
    idx4 |= (((w_e1 >> p) & 0x01010101u) << 1u) | (((w_e2 >> p) & 0x01010101u) << 2u);
    idx4 |= ((((lb0 >> sh0) & 0xFu) * 0x08040201u) & 0x08080808u) |
            ((((lb1 >> sh0) & 0xFu) * 0x10080402u) & 0x10101010u) |
            ((((lb2 >> sh0) & 0xFu) * 0x20100804u) & 0x20202020u) |
            ((((lb3 >> sh0) & 0xFu) * 0x40201008u) & 0x40404040u);
    return idx4;
}

uint vtq_swar_idx4_k4_u2(uint lb0, uint lb1, uint lb2, uint lb3,
                         uint w_e2, uint w_u2, uint p, uint k2sh, uint sh0) {
    uint idx4 = ((w_u2 >> k2sh) & 0x03030303u) | (((w_e2 >> p) & 0x01010101u) << 2u);
    idx4 |= ((((lb0 >> sh0) & 0xFu) * 0x08040201u) & 0x08080808u) |
            ((((lb1 >> sh0) & 0xFu) * 0x10080402u) & 0x10101010u) |
            ((((lb2 >> sh0) & 0xFu) * 0x20100804u) & 0x20202020u) |
            ((((lb3 >> sh0) & 0xFu) * 0x40201008u) & 0x40404040u);
    return idx4;
}

uint vtq_swar_idx4_k5(uint lb0, uint lb1, uint lb2, uint lb3, uint lsb16,
                      uint w_e3, uint w_e2, uint w_e1, uint p, uint sh0) {
    uint idx4 = ((((lsb16 >> sh0) & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u;
    idx4 |= (((w_e1 >> p) & 0x01010101u) << 1u) | (((w_e2 >> p) & 0x01010101u) << 2u) |
            (((w_e3 >> p) & 0x01010101u) << 3u);
    idx4 |= ((((lb0 >> sh0) & 0xFu) * 0x10080402u) & 0x10101010u) |
            ((((lb1 >> sh0) & 0xFu) * 0x20100804u) & 0x20202020u) |
            ((((lb2 >> sh0) & 0xFu) * 0x40201008u) & 0x40404040u) |
            ((((lb3 >> sh0) & 0xFu) * 0x80402010u) & 0x80808080u);
    return idx4;
}

uint vtq_swar_idx4_k5_u2eo(uint lb0, uint lb1, uint lb2, uint lb3,
                           uint w_e3, uint w_e2, uint w_u2, uint p, uint k2sh, uint sh0) {
    uint idx4 = ((w_u2 >> k2sh) & 0x03030303u) | (((w_e2 >> p) & 0x01010101u) << 2u) |
                (((w_e3 >> p) & 0x01010101u) << 3u);
    idx4 |= ((((lb0 >> sh0) & 0xFu) * 0x10080402u) & 0x10101010u) |
            ((((lb1 >> sh0) & 0xFu) * 0x20100804u) & 0x20202020u) |
            ((((lb2 >> sh0) & 0xFu) * 0x40201008u) & 0x40404040u) |
            ((((lb3 >> sh0) & 0xFu) * 0x80402010u) & 0x80808080u);
    return idx4;
}

/* Spread 4 bits (b0..b3) to reversed nibble positions {12, 8, 4, 0} for D4/D4_EQ SWAR LSB. */
uint vtq_spread4_rev(uint b) {
    return ((b & 1u) << 12u) | ((b & 2u) << 7u) | ((b & 4u) << 2u) | ((b >> 3u) & 1u);
}

/* Compute 16-bit LSB mask (bit 15-j = col j) for GOSSET84, D4, or D4_EQ in one shot. */
uint vtq_lsb16_u32(uint64_t lsb_plane, uint frac_kind, uint g, uint r) {
    PtrU8RO p = PtrU8RO(lsb_plane);
    if (frac_kind == kVtqFracGosset84) {
        uint hb = uint(p.v[(g << 4u) + r]);
        return (vtq_ham_cw8(hb & 0x0Fu) << 8u) | vtq_ham_cw8(hb >> 4u);
    }
    uint byte_idx = (g << 3u) + (r >> 1u);
    uint sh = (r & 1u) << 2u;
    uint b0 = (uint(p.v[byte_idx]) >> sh) & 0x0Fu;
    if (frac_kind == kVtqFracD4) {
        uint b1 = (uint(p.v[128u + byte_idx]) >> sh) & 0x0Fu;
        uint b2 = (uint(p.v[256u + byte_idx]) >> sh) & 0x0Fu;
        uint b3 = b0 ^ b1 ^ b2;
        return (vtq_spread4_rev(b0) << 3u) | (vtq_spread4_rev(b1) << 2u) |
               (vtq_spread4_rev(b2) << 1u) | vtq_spread4_rev(b3);
    }
    return vtq_spread4_rev(b0) * 0xFu;
}

/* SWAR 4-weight byte-packed label & u builders for k=6 (9-bit LUT index: (lb << 5) | u). */
uint vtq_swar_lb4_nl16(uint lb0, uint lb1, uint lb2, uint lb3, uint sh0) {
    return (((((lb0 >> sh0) & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u) |
           (((((lb1 >> sh0) & 0xFu) * 0x08040201u) >> 2u) & 0x02020202u) |
           (((((lb2 >> sh0) & 0xFu) * 0x08040201u) >> 1u) & 0x04040404u) |
           ((((lb3 >> sh0) & 0xFu) * 0x08040201u) & 0x08080808u);
}

uint vtq_swar_u4_k6(uint lsb16, uint w_e4, uint w_e3, uint w_e2, uint w_e1, uint p, uint sh0) {
    return (((((lsb16 >> sh0) & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u) |
           (((w_e1 >> p) & 0x01010101u) << 1u) |
           (((w_e2 >> p) & 0x01010101u) << 2u) |
           (((w_e3 >> p) & 0x01010101u) << 3u) |
           (((w_e4 >> p) & 0x01010101u) << 4u);
}

uint vtq_swar_u4_k6_u4(uint w_e4, uint w_u4, uint p, uint k4sh) {
    return ((w_u4 >> k4sh) & 0x0F0F0F0Fu) | (((w_e4 >> p) & 0x01010101u) << 4u);
}

uvec4 vtq_pack_f16x8(vec4 lo, vec4 hi) {
    return uvec4(packHalf2x16(lo.xy), packHalf2x16(lo.zw),
                 packHalf2x16(hi.xy), packHalf2x16(hi.zw));
}

#if defined(VTQ_NEED_GENERIC_UNPACK)

uint vtq_unpack_eo(uint64_t plane, uint g, uint r, uint j) {
    uint odd = r & 1u;
    uint p = r >> 1u;
    return (uint(PtrU8RO(plane).v[(g << 5u) + (odd << 4u) + j]) >> p) & 1u;
}

uint vtq_unpack_u2(uint64_t plane, uint g, uint r, uint j) {
    uint hp = r >> 3u;
    uint odd = r & 1u;
    uint k2 = (r >> 1u) & 3u;
    return (uint(PtrU8RO(plane).v[(g << 6u) + (hp << 5u) + (odd << 4u) + j]) >> (k2 << 1u)) & 3u;
}

uint vtq_unpack_u4(uint64_t plane, uint g, uint r, uint j) {
    uint qp = r >> 2u;
    uint odd = r & 1u;
    uint k4 = (r >> 1u) & 1u;
    return (uint(PtrU8RO(plane).v[(g << 7u) + (qp << 5u) + (odd << 4u) + j]) >> (k4 << 2u)) & 15u;
}

uint vtq_unpack_lsb(uint64_t plane, uint frac_kind, uint g, uint r, uint j) {
    if (frac_kind == kVtqFracPlain) {
        return vtq_unpack_eo(plane, g, r, j);
    }
    PtrU8RO p = PtrU8RO(plane);
    if (frac_kind == kVtqFracGosset84) {
        uint hb = uint(p.v[(g << 4u) + r]);
        uint nib = (j < 8u) ? (hb & 0x0Fu) : (hb >> 4u);
        uint cw = vtq_ham_cw8(nib);
        return (cw >> (7u - (j & 7u))) & 1u;
    }
    uint byte_idx = (g << 3u) + (r >> 1u);
    uint bit_idx = ((r & 1u) << 2u) | (j >> 2u);
    if (frac_kind == kVtqFracD4) {
        uint t = j & 3u;
        if (t < 3u) {
            return (uint(p.v[128u * t + byte_idx]) >> bit_idx) & 1u;
        }
        uint xored = uint(p.v[byte_idx]) ^ uint(p.v[128u + byte_idx]) ^ uint(p.v[256u + byte_idx]);
        return (xored >> bit_idx) & 1u;
    }
    return (uint(p.v[byte_idx]) >> bit_idx) & 1u;
}

uint vtq_unpack_u(uint64_t st, uint k_bits, uint frac_kind, uint u_layout,
                  uint g, uint r, uint j) {
    if (u_layout == kVtqULsbOnly) {
        return vtq_unpack_lsb(st + 512ul, frac_kind, g, r, j);
    }
    if (u_layout == kVtqUEo1) {
        return vtq_unpack_eo(st + 512ul, g, r, j);
    }
    if (u_layout == kVtqUEoU2) {
        return (vtq_unpack_eo(st + 512ul, g, r, j) << 2u) | vtq_unpack_u2(st + 1024ul, g, r, j);
    }
    if (u_layout == kVtqUEoU2Eo) {
        return (vtq_unpack_eo(st + 512ul, g, r, j) << 3u) |
               (vtq_unpack_eo(st + 2048ul, g, r, j) << 2u) | vtq_unpack_u2(st + 1024ul, g, r, j);
    }
    if (u_layout == kVtqUEoU4) {
        return (vtq_unpack_eo(st + 512ul, g, r, j) << 4u) | vtq_unpack_u4(st + 1024ul, g, r, j);
    }
    uint u = vtq_unpack_eo(st + 512ul, g, r, j) << (k_bits - 2u);
    uint off = 1024u;
    for (int bit = int(k_bits) - 3; bit >= 1; --bit) {
        u |= vtq_unpack_eo(st + uint64_t(off), g, r, j) << uint(bit);
        off += 512u;
    }
    u |= vtq_unpack_lsb(st + uint64_t(off), frac_kind, g, r, j);
    return u;
}

#endif /* VTQ_NEED_GENERIC_UNPACK */

#if defined(VTQ_NEED_SWAR_DOT_F32) || defined(VTQ_NEED_SWAR_DECODE_F16)
/* Shared LUT / band metadata for Wave32 SWAR decode + CoopMat F16 prefill (dense & MoE).
 * `s_vtq_lut` holds exact integers in [-127, 127] as native 32-bit float (2 KiB SMEM).
 * `s_vtq_gain[i]` stores `gain_f32[i] * (tab_unit * usb_unit)` to save 1 FMUL/sub-block. */
shared float s_vtq_lut[512];
shared float s_vtq_gain[8];
#endif

#if defined(VTQ_NEED_SWAR_DOT_F32)

float vtq_dot4_lut(uint idx4, vec4 xv, float d0) {
    d0 = fma(s_vtq_lut[idx4 & 0xFFu], xv.x, d0);
    d0 = fma(s_vtq_lut[(idx4 >> 8u) & 0xFFu], xv.y, d0);
    d0 = fma(s_vtq_lut[(idx4 >> 16u) & 0xFFu], xv.z, d0);
    d0 = fma(s_vtq_lut[idx4 >> 24u], xv.w, d0);
    return d0;
}

float vtq_dot4_lut9(uint lb4, uint u4, vec4 xv, float d0) {
    d0 = fma(s_vtq_lut[((lb4 & 0xFu) << 5u) | (u4 & 0x1Fu)], xv.x, d0);
    d0 = fma(s_vtq_lut[(((lb4 >> 8u) & 0xFu) << 5u) | ((u4 >> 8u) & 0x1Fu)], xv.y, d0);
    d0 = fma(s_vtq_lut[(((lb4 >> 16u) & 0xFu) << 5u) | ((u4 >> 16u) & 0x1Fu)], xv.z, d0);
    d0 = fma(s_vtq_lut[((lb4 >> 24u) << 5u) | (u4 >> 24u)], xv.w, d0);
    return d0;
}

/* Unified 16-weight SWAR F32 dot product covering ALL 20 nl==16 VTQ formats (`fast_mode` 1..10). */
float vtq_swar_dot16_f32(uint64_t st, uint g, uint r, uint odd, uint p, uint eo_off,
                         uint fast_mode, uint frac_kind, uint lb0, uint lb1, uint lb2, uint lb3,
                         PtrF32v4RO xp) {
    float d0 = 0.0f;
    if (fast_mode == kVtqFastK3Plain) {
        uvec4 eo1 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 eo0 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint idx4 = vtq_swar_idx4_k3_plain(lb0, lb1, lb2, lb3, eo1[q], eo0[q], p,
                                               12u - (q << 2u));
            d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
        }
    } else if (fast_mode == kVtqFastK4Frac) {
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 eo1 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
        uint lsb16 = vtq_lsb16_u32(st + 1536ul, frac_kind, g, r);
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint idx4 = vtq_swar_idx4_k4(lb0, lb1, lb2, lb3, lsb16, eo2[q], eo1[q], p,
                                         12u - (q << 2u));
            d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
        }
    } else if (fast_mode == kVtqFastK5Frac) {
        uvec4 eo3 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
        uvec4 eo1 = PtrU32v4RO(st + uint64_t(1536u + eo_off)).v[0];
        uint lsb16 = vtq_lsb16_u32(st + 2048ul, frac_kind, g, r);
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint idx4 = vtq_swar_idx4_k5(lb0, lb1, lb2, lb3, lsb16, eo3[q], eo2[q], eo1[q], p,
                                         12u - (q << 2u));
            d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
        }
    } else if (fast_mode == kVtqFastK6Frac) {
        uvec4 eo4 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 eo3 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(1536u + eo_off)).v[0];
        uvec4 eo1 = PtrU32v4RO(st + uint64_t(2048u + eo_off)).v[0];
        uint lsb16 = vtq_lsb16_u32(st + 2560ul, frac_kind, g, r);
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint sh0 = 12u - (q << 2u);
            uint lb4 = vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, sh0);
            uint u4 = vtq_swar_u4_k6(lsb16, eo4[q], eo3[q], eo2[q], eo1[q], p, sh0);
            d0 = vtq_dot4_lut9(lb4, u4, xp.v[q], d0);
        }
    } else if (fast_mode == kVtqFastK5U2Eo) {
        uint u2_off = (g << 6u) + ((r >> 3u) << 5u) + (odd << 4u);
        uint k2sh = ((r >> 1u) & 3u) << 1u;
        uvec4 eo3 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 u2v = PtrU32v4RO(st + uint64_t(1024u + u2_off)).v[0];
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(2048u + eo_off)).v[0];
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint idx4 = vtq_swar_idx4_k5_u2eo(lb0, lb1, lb2, lb3, eo3[q], eo2[q], u2v[q], p, k2sh,
                                              12u - (q << 2u));
            d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
        }
    } else if (fast_mode == kVtqFastK4U2) {
        uint u2_off = (g << 6u) + ((r >> 3u) << 5u) + (odd << 4u);
        uint k2sh = ((r >> 1u) & 3u) << 1u;
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 u2v = PtrU32v4RO(st + uint64_t(1024u + u2_off)).v[0];
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint idx4 = vtq_swar_idx4_k4_u2(lb0, lb1, lb2, lb3, eo2[q], u2v[q], p, k2sh,
                                            12u - (q << 2u));
            d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
        }
    } else if (fast_mode == kVtqFastK3Frac) {
        uvec4 eo1 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uint lsb16 = vtq_lsb16_u32(st + 1024ul, frac_kind, g, r);
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint idx4 = vtq_swar_idx4_k3(lb0, lb1, lb2, lb3, lsb16, eo1[q], p, 12u - (q << 2u));
            d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
        }
    } else if (fast_mode == kVtqFastK6U4) {
        uint u4_off = (g << 7u) + ((r >> 2u) << 5u) + (odd << 4u);
        uint k4sh = ((r >> 1u) & 1u) << 2u;
        uvec4 eo4 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 u4v = PtrU32v4RO(st + uint64_t(1024u + u4_off)).v[0];
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint sh0 = 12u - (q << 2u);
            uint lb4 = vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, sh0);
            uint u4 = vtq_swar_u4_k6_u4(eo4[q], u4v[q], p, k4sh);
            d0 = vtq_dot4_lut9(lb4, u4, xp.v[q], d0);
        }
    } else if (fast_mode == kVtqFastK2Frac) {
        uint lsb16 = vtq_lsb16_u32(st + 512ul, frac_kind, g, r);
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint idx4 = vtq_swar_idx4_k2(lb0, lb1, lb2, lb3, lsb16, 12u - (q << 2u));
            d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
        }
    } else { /* kVtqFastK2Plain */
        uvec4 eo0 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint idx4 = vtq_swar_idx4_k2_plain(lb0, lb1, lb2, lb3, eo0[q], p, 12u - (q << 2u));
            d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
        }
    }
    return d0;
}

#endif /* VTQ_NEED_SWAR_DOT_F32 */

#if defined(VTQ_NEED_SWAR_DECODE_F16)

void vtq_cm_wg_barrier() {
    memoryBarrierShared();
    barrier();
}

void vtq_cm_subgroup_smem_barrier() {
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                   gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
}

uvec2 vtq_lut4_pack_f16(uint idx4, float scale) {
    vec4 f4 = vec4(s_vtq_lut[idx4 & 0xFFu],
                   s_vtq_lut[(idx4 >> 8u) & 0xFFu],
                   s_vtq_lut[(idx4 >> 16u) & 0xFFu],
                   s_vtq_lut[idx4 >> 24u]) * scale;
    return uvec2(packHalf2x16(f4.xy), packHalf2x16(f4.zw));
}

uvec2 vtq_lut4_pack_f16_k6(uint lb4, uint u4, float scale) {
    vec4 f4 = vec4(s_vtq_lut[((lb4 & 0xFu) << 5u) | (u4 & 0x1Fu)],
                   s_vtq_lut[(((lb4 >> 8u) & 0xFu) << 5u) | ((u4 >> 8u) & 0x1Fu)],
                   s_vtq_lut[(((lb4 >> 16u) & 0xFu) << 5u) | ((u4 >> 16u) & 0x1Fu)],
                   s_vtq_lut[((lb4 >> 24u) << 5u) | (u4 >> 24u)]) * scale;
    return uvec2(packHalf2x16(f4.xy), packHalf2x16(f4.zw));
}

/* Unified 16-weight SWAR F16 decode helper covering ALL 20 nl==16 VTQ formats (`fast_mode` 1..10). */
void vtq_decode_sub16_swar_f16(uint64_t st, uint g, uint r, uint odd, uint p, uint eo_off,
                               float scale, uint fast_mode, uint frac_kind,
                               uint lb0, uint lb1, uint lb2, uint lb3,
                               out uvec4 out0, out uvec4 out1) {
    uvec2 p0, p1, p2, p3;
    if (fast_mode == kVtqFastK3Plain) {
        uvec4 eo1 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 eo0 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
        p0 = vtq_lut4_pack_f16(vtq_swar_idx4_k3_plain(lb0, lb1, lb2, lb3, eo1.x, eo0.x, p, 12u), scale);
        p1 = vtq_lut4_pack_f16(vtq_swar_idx4_k3_plain(lb0, lb1, lb2, lb3, eo1.y, eo0.y, p, 8u),  scale);
        p2 = vtq_lut4_pack_f16(vtq_swar_idx4_k3_plain(lb0, lb1, lb2, lb3, eo1.z, eo0.z, p, 4u),  scale);
        p3 = vtq_lut4_pack_f16(vtq_swar_idx4_k3_plain(lb0, lb1, lb2, lb3, eo1.w, eo0.w, p, 0u),  scale);
    } else if (fast_mode == kVtqFastK4Frac) {
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 eo1 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
        uint lsb16 = vtq_lsb16_u32(st + 1536ul, frac_kind, g, r);
        p0 = vtq_lut4_pack_f16(vtq_swar_idx4_k4(lb0, lb1, lb2, lb3, lsb16, eo2.x, eo1.x, p, 12u), scale);
        p1 = vtq_lut4_pack_f16(vtq_swar_idx4_k4(lb0, lb1, lb2, lb3, lsb16, eo2.y, eo1.y, p, 8u),  scale);
        p2 = vtq_lut4_pack_f16(vtq_swar_idx4_k4(lb0, lb1, lb2, lb3, lsb16, eo2.z, eo1.z, p, 4u),  scale);
        p3 = vtq_lut4_pack_f16(vtq_swar_idx4_k4(lb0, lb1, lb2, lb3, lsb16, eo2.w, eo1.w, p, 0u),  scale);
    } else if (fast_mode == kVtqFastK5Frac) {
        uvec4 eo3 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
        uvec4 eo1 = PtrU32v4RO(st + uint64_t(1536u + eo_off)).v[0];
        uint lsb16 = vtq_lsb16_u32(st + 2048ul, frac_kind, g, r);
        p0 = vtq_lut4_pack_f16(vtq_swar_idx4_k5(lb0, lb1, lb2, lb3, lsb16, eo3.x, eo2.x, eo1.x, p, 12u), scale);
        p1 = vtq_lut4_pack_f16(vtq_swar_idx4_k5(lb0, lb1, lb2, lb3, lsb16, eo3.y, eo2.y, eo1.y, p, 8u),  scale);
        p2 = vtq_lut4_pack_f16(vtq_swar_idx4_k5(lb0, lb1, lb2, lb3, lsb16, eo3.z, eo2.z, eo1.z, p, 4u),  scale);
        p3 = vtq_lut4_pack_f16(vtq_swar_idx4_k5(lb0, lb1, lb2, lb3, lsb16, eo3.w, eo2.w, eo1.w, p, 0u),  scale);
    } else if (fast_mode == kVtqFastK6Frac) {
        uvec4 eo4 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 eo3 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(1536u + eo_off)).v[0];
        uvec4 eo1 = PtrU32v4RO(st + uint64_t(2048u + eo_off)).v[0];
        uint lsb16 = vtq_lsb16_u32(st + 2560ul, frac_kind, g, r);
        p0 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 12u),
                                  vtq_swar_u4_k6(lsb16, eo4.x, eo3.x, eo2.x, eo1.x, p, 12u), scale);
        p1 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 8u),
                                  vtq_swar_u4_k6(lsb16, eo4.y, eo3.y, eo2.y, eo1.y, p, 8u), scale);
        p2 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 4u),
                                  vtq_swar_u4_k6(lsb16, eo4.z, eo3.z, eo2.z, eo1.z, p, 4u), scale);
        p3 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 0u),
                                  vtq_swar_u4_k6(lsb16, eo4.w, eo3.w, eo2.w, eo1.w, p, 0u), scale);
    } else if (fast_mode == kVtqFastK5U2Eo) {
        uint u2_off = (g << 6u) + ((r >> 3u) << 5u) + (odd << 4u);
        uint k2sh = ((r >> 1u) & 3u) << 1u;
        uvec4 eo3 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 u2v = PtrU32v4RO(st + uint64_t(1024u + u2_off)).v[0];
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(2048u + eo_off)).v[0];
        p0 = vtq_lut4_pack_f16(vtq_swar_idx4_k5_u2eo(lb0, lb1, lb2, lb3, eo3.x, eo2.x, u2v.x, p, k2sh, 12u), scale);
        p1 = vtq_lut4_pack_f16(vtq_swar_idx4_k5_u2eo(lb0, lb1, lb2, lb3, eo3.y, eo2.y, u2v.y, p, k2sh, 8u),  scale);
        p2 = vtq_lut4_pack_f16(vtq_swar_idx4_k5_u2eo(lb0, lb1, lb2, lb3, eo3.z, eo2.z, u2v.z, p, k2sh, 4u),  scale);
        p3 = vtq_lut4_pack_f16(vtq_swar_idx4_k5_u2eo(lb0, lb1, lb2, lb3, eo3.w, eo2.w, u2v.w, p, k2sh, 0u),  scale);
    } else if (fast_mode == kVtqFastK4U2) {
        uint u2_off = (g << 6u) + ((r >> 3u) << 5u) + (odd << 4u);
        uint k2sh = ((r >> 1u) & 3u) << 1u;
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 u2v = PtrU32v4RO(st + uint64_t(1024u + u2_off)).v[0];
        p0 = vtq_lut4_pack_f16(vtq_swar_idx4_k4_u2(lb0, lb1, lb2, lb3, eo2.x, u2v.x, p, k2sh, 12u), scale);
        p1 = vtq_lut4_pack_f16(vtq_swar_idx4_k4_u2(lb0, lb1, lb2, lb3, eo2.y, u2v.y, p, k2sh, 8u),  scale);
        p2 = vtq_lut4_pack_f16(vtq_swar_idx4_k4_u2(lb0, lb1, lb2, lb3, eo2.z, u2v.z, p, k2sh, 4u),  scale);
        p3 = vtq_lut4_pack_f16(vtq_swar_idx4_k4_u2(lb0, lb1, lb2, lb3, eo2.w, u2v.w, p, k2sh, 0u),  scale);
    } else if (fast_mode == kVtqFastK3Frac) {
        uvec4 eo1 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uint lsb16 = vtq_lsb16_u32(st + 1024ul, frac_kind, g, r);
        p0 = vtq_lut4_pack_f16(vtq_swar_idx4_k3(lb0, lb1, lb2, lb3, lsb16, eo1.x, p, 12u), scale);
        p1 = vtq_lut4_pack_f16(vtq_swar_idx4_k3(lb0, lb1, lb2, lb3, lsb16, eo1.y, p, 8u),  scale);
        p2 = vtq_lut4_pack_f16(vtq_swar_idx4_k3(lb0, lb1, lb2, lb3, lsb16, eo1.z, p, 4u),  scale);
        p3 = vtq_lut4_pack_f16(vtq_swar_idx4_k3(lb0, lb1, lb2, lb3, lsb16, eo1.w, p, 0u),  scale);
    } else if (fast_mode == kVtqFastK6U4) {
        uint u4_off = (g << 7u) + ((r >> 2u) << 5u) + (odd << 4u);
        uint k4sh = ((r >> 1u) & 1u) << 2u;
        uvec4 eo4 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 u4v = PtrU32v4RO(st + uint64_t(1024u + u4_off)).v[0];
        p0 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 12u),
                                  vtq_swar_u4_k6_u4(eo4.x, u4v.x, p, k4sh), scale);
        p1 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 8u),
                                  vtq_swar_u4_k6_u4(eo4.y, u4v.y, p, k4sh), scale);
        p2 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 4u),
                                  vtq_swar_u4_k6_u4(eo4.z, u4v.z, p, k4sh), scale);
        p3 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 0u),
                                  vtq_swar_u4_k6_u4(eo4.w, u4v.w, p, k4sh), scale);
    } else if (fast_mode == kVtqFastK2Frac) {
        uint lsb16 = vtq_lsb16_u32(st + 512ul, frac_kind, g, r);
        p0 = vtq_lut4_pack_f16(vtq_swar_idx4_k2(lb0, lb1, lb2, lb3, lsb16, 12u), scale);
        p1 = vtq_lut4_pack_f16(vtq_swar_idx4_k2(lb0, lb1, lb2, lb3, lsb16, 8u),  scale);
        p2 = vtq_lut4_pack_f16(vtq_swar_idx4_k2(lb0, lb1, lb2, lb3, lsb16, 4u),  scale);
        p3 = vtq_lut4_pack_f16(vtq_swar_idx4_k2(lb0, lb1, lb2, lb3, lsb16, 0u),  scale);
    } else { /* kVtqFastK2Plain */
        uvec4 eo0 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        p0 = vtq_lut4_pack_f16(vtq_swar_idx4_k2_plain(lb0, lb1, lb2, lb3, eo0.x, p, 12u), scale);
        p1 = vtq_lut4_pack_f16(vtq_swar_idx4_k2_plain(lb0, lb1, lb2, lb3, eo0.y, p, 8u),  scale);
        p2 = vtq_lut4_pack_f16(vtq_swar_idx4_k2_plain(lb0, lb1, lb2, lb3, eo0.z, p, 4u),  scale);
        p3 = vtq_lut4_pack_f16(vtq_swar_idx4_k2_plain(lb0, lb1, lb2, lb3, eo0.w, p, 0u),  scale);
    }
    out0 = uvec4(p0.x, p0.y, p1.x, p1.y);
    out1 = uvec4(p2.x, p2.y, p3.x, p3.y);
}

/* Fast-path 16-weight SWAR F16 decode for ALL 20 nl==16 formats (16B-aligned full sub-block).
 * All 32 lanes in a warp must reach `subgroupShuffle` uniformly; `valid_band` is uniform per 16-lane half-warp. */
void vtq_decode_sub16_fast_f16(uint64_t st, uint g, uint r, uint odd, uint p,
                               uint cg_u32_off, uint eo_off, float usb_f,
                               uint hdr_off, uint h_bits, uint fast_mode, uint frac_kind,
                               uint lane_prev, bool valid_band, bool valid_row,
                               out uvec4 out0, out uvec4 out1) {
    uint w_cur = 0u;
    if (valid_band) {
        uint w32 = PtrU32RO(st + uint64_t(cg_u32_off)).v[0];
        w_cur = (w32 >> (odd << 4u)) & 0xFFFFu;
    }
    uint w_prev = subgroupShuffle(w_cur, lane_prev);
    if (!valid_row) {
        out0 = uvec4(0u);
        out1 = uvec4(0u);
        return;
    }

    uint lb0, lb1, lb2, lb3;
    vtq_galois_swar16_nl16(((w_prev & 0x1FFu) << 16u) | w_cur, lb0, lb1, lb2, lb3);
    uint g_idx = vtq_read_hdr_g_idx_u32(st, hdr_off, h_bits, g, r);
    float scale = s_vtq_gain[g_idx] * usb_f;
    vtq_decode_sub16_swar_f16(st, g, r, odd, p, eo_off, scale, fast_mode, frac_kind,
                              lb0, lb1, lb2, lb3, out0, out1);
}

/* General uniform-slice 16-weight SWAR F16 decode (covers all u_layout, frac_kind, h_bits, nl, and K-tails). */
void vtq_decode_sub16_unif_f16(uint64_t st, uint g, uint r, uint col_base, uint x_cols, bool full_sub,
                               uint k_bits, uint frac_kind, uint nl, uint h_bits, uint u_layout,
                               uint st_bytes, uint hdr_off, out uvec4 out0, out uvec4 out1) {
    PtrU8RO st_p = PtrU8RO(st);
    PtrU8RO cg = PtrU8RO(st + uint64_t(g << 5u));
    uint prev_r = (r + 15u) & 15u;
    uint w_prev = uint(cg.v[prev_r * 2u]) | (uint(cg.v[prev_r * 2u + 1u]) << 8u);
    uint w_cur = uint(cg.v[r * 2u]) | (uint(cg.v[r * 2u + 1u]) << 8u);
    uint bits25 = ((w_prev & 0x1FFu) << 16u) | w_cur;

    uint g_idx = 0u;
    for (uint hb = 0u; hb < h_bits; ++hb) {
        uint pos = hdr_off + (g * h_bits + hb) * 2u;
        uint hw = uint(st_p.v[pos]) | (uint(st_p.v[pos + 1u]) << 8u);
        g_idx |= ((hw >> r) & 1u) << hb;
    }
    float scale = s_vtq_gain[g_idx] * float(uint(st_p.v[st_bytes - 16u + r]));

    out0 = uvec4(0u);
    out1 = uvec4(0u);
    uint fm = (full_sub && ((uint(st) & 15u) == 0u))
                  ? vtq_classify_fast_mode(k_bits, frac_kind, nl, h_bits, u_layout)
                  : kVtqFastNone;
    if (fm != kVtqFastNone) {
        uint lb0, lb1, lb2, lb3;
        vtq_galois_swar16_nl16(bits25, lb0, lb1, lb2, lb3);
        uint odd = r & 1u;
        uint p = r >> 1u;
        uint eo_off = (g << 5u) + (odd << 4u);
        vtq_decode_sub16_swar_f16(st, g, r, odd, p, eo_off, scale, fm, frac_kind,
                                  lb0, lb1, lb2, lb3, out0, out1);
        return;
    }

    uint u_shift = k_bits - 1u;
    [[dont_unroll]] for (uint q = 0u; q < 4u; ++q) {
        vec4 f4 = vec4(0.0f);
        [[dont_unroll]] for (uint k = 0u; k < 4u; ++k) {
            uint j = (q << 2u) + k;
            if (full_sub || col_base + j < x_cols) {
                uint lb = vtq_galois_label((bits25 >> (15u - j)) & 0x3FFu, nl);
                uint u = vtq_unpack_u(st, k_bits, frac_kind, u_layout, g, r, j);
                f4[k] = float(s_vtq_lut[(lb << u_shift) | u]) * scale;
            }
        }
        uint p01 = packHalf2x16(f4.xy);
        uint p23 = packHalf2x16(f4.zw);
        if (q < 2u) { out0[q * 2u + 0u] = p01; out0[q * 2u + 1u] = p23; }
        else        { out1[(q - 2u) * 2u + 0u] = p01; out1[(q - 2u) * 2u + 1u] = p23; }
    }
}

/* Fallback per-row decode when the 64-row window spans multiple slices or unaligned slice start. */
void vtq_decode_sub16_mixed_f16(uint64_t w_data, uint64_t slices, uint num_slices, uint slice_cols,
                                uint64_t codecs, uint row_idx, uint g, uint sb, uint nsb,
                                uint col_base, uint x_cols, bool full_sub,
                                out uvec4 out0, out uvec4 out1) {
    out0 = uvec4(0u);
    out1 = uvec4(0u);
    PtrU32RO sl_p = PtrU32RO(slices);
    for (uint s = 0u; s < num_slices; ++s) {
        uint base = s * slice_cols;
        uint r0 = sl_p.v[base + 0u];
        uint r1 = sl_p.v[base + 1u];
        if (row_idx >= r0 && row_idx < r1) {
            uint local_r = row_idx - r0;
            uint local_bg = local_r >> 4u;
            uint r_st = local_r & 15u;
            uint prev_r = (r_st + 15u) & 15u;
            uint sl_fi = sl_p.v[base + 2u];
            uint sl_off = sl_p.v[base + 3u];
            uint64_t cp = codecs + uint64_t(sl_fi) * uint64_t(kVtqCodecStride);
            PtrU8RO cp_p = PtrU8RO(cp);
            uint k_bits = uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_K_BITS]);
            uint frac_kind = uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_FRAC_KIND]);
            uint nl = uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_NL]);
            uint h_bits = uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_H_BITS]);
            uint u_layout = uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_U_LAYOUT]);
            uint st_bytes = uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_ST_BYTES]) |
                            (uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_ST_BYTES + 1u]) << 8u);
            uint hdr_off = uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_HDR_OFFSET]) |
                           (uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_HDR_OFFSET + 1u]) << 8u);
            uint u_cnt = 1u << (k_bits - 1u);
            float unit_mul =
                uintBitsToFloat(vtq_read_u32_le(cp, VTQ_TRELLIS_CODEC_OFF_TAB_UNIT)) *
                uintBitsToFloat(vtq_read_u32_le(cp, VTQ_TRELLIS_CODEC_OFF_USB_UNIT));

            uint64_t st = w_data + uint64_t(sl_off) +
                          (uint64_t(local_bg) * uint64_t(nsb) + uint64_t(sb)) * uint64_t(st_bytes);
            PtrU8RO st_p = PtrU8RO(st);
            PtrU8RO cg = PtrU8RO(st + uint64_t(g << 5u));
            uint w_prev = uint(cg.v[prev_r * 2u]) | (uint(cg.v[prev_r * 2u + 1u]) << 8u);
            uint w_cur = uint(cg.v[r_st * 2u]) | (uint(cg.v[r_st * 2u + 1u]) << 8u);
            uint bits25 = ((w_prev & 0x1FFu) << 16u) | w_cur;
            uint g_idx = 0u;
            for (uint hb = 0u; hb < h_bits; ++hb) {
                uint pos = hdr_off + (g * h_bits + hb) * 2u;
                uint hw = uint(st_p.v[pos]) | (uint(st_p.v[pos + 1u]) << 8u);
                g_idx |= ((hw >> r_st) & 1u) << hb;
            }
            float scale =
                uintBitsToFloat(vtq_read_u32_le(cp, VTQ_TRELLIS_CODEC_OFF_GAIN_F32 + (g_idx << 2u))) *
                (float(uint(st_p.v[st_bytes - 16u + r_st])) * unit_mul);
            [[dont_unroll]] for (uint q = 0u; q < 4u; ++q) {
                vec4 f4 = vec4(0.0f);
                [[dont_unroll]] for (uint k = 0u; k < 4u; ++k) {
                    uint j = (q << 2u) + k;
                    if (full_sub || col_base + j < x_cols) {
                        uint lb = vtq_galois_label((bits25 >> (15u - j)) & 0x3FFu, nl);
                        uint u = vtq_unpack_u(st, k_bits, frac_kind, u_layout, g, r_st, j);
                        uint sb_u = uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_SIGNED_LUT + lb * u_cnt + u]);
                        f4[k] = float(int(sb_u << 24u) >> 24) * scale;
                    }
                }
                uint p01 = packHalf2x16(f4.xy);
                uint p23 = packHalf2x16(f4.zw);
                if (q < 2u) { out0[q * 2u + 0u] = p01; out0[q * 2u + 1u] = p23; }
                else        { out1[(q - 2u) * 2u + 0u] = p01; out1[(q - 2u) * 2u + 1u] = p23; }
            }
            return;
        }
    }
}

#endif /* VTQ_NEED_SWAR_DECODE_F16 */
