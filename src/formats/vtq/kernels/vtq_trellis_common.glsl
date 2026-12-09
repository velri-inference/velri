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
    if ((uint(base) & 3u) == 0u) {
        return PtrF32RO(base + uint64_t(idx) * 4ul).v[0];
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

/* True for ALL 20 nl==16 VTQ format codes (100% uvec4 + unified SWAR). */
bool vtq_is_fast_nl16(uint k_bits, uint nl, uint h_bits) {
    return (nl == 16u) && (k_bits >= 2u) && (k_bits <= 6u) && (h_bits >= 1u) && (h_bits <= 3u);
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

/* Spread 4 bits (b0..b3) to reversed nibble positions {12, 8, 4, 0} for D4/D4_EQ SWAR LSB. */
uint vtq_spread4_rev(uint b) {
    return ((b & 1u) << 12u) | ((b & 2u) << 7u) | ((b & 4u) << 2u) | ((b >> 3u) & 1u);
}

/* Spread 16-bit LSB mask (bit 15-j = col j) into 16 byte-packed {0,1} lanes in uvec4. */
uvec4 vtq_spread_lsb16_u4(uint lsb16) {
    return uvec4(
        ((((lsb16 >> 12u) & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u,
        ((((lsb16 >>  8u) & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u,
        ((((lsb16 >>  4u) & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u,
        (((lsb16          & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u);
}

/* SWAR 4-weight byte-packed Galois-1024 label builder (nl==16, each byte in 0..15). */
uint vtq_swar_lb4_nl16(uint lb0, uint lb1, uint lb2, uint lb3, uint sh0) {
    return (((((lb0 >> sh0) & 0xFu) * 0x08040201u) >> 3u) & 0x01010101u) |
           (((((lb1 >> sh0) & 0xFu) * 0x08040201u) >> 2u) & 0x02020202u) |
           (((((lb2 >> sh0) & 0xFu) * 0x08040201u) >> 1u) & 0x04040404u) |
           ((((lb3 >> sh0) & 0xFu) * 0x08040201u) & 0x08080808u);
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

shared float s_vtq_lut[512];
shared float s_vtq_gain[8];
shared uint8_t s_vtq_ham[16];

void vtq_load_lut_smem(uint tid, uint64_t cp, uint nl, uint k_bits) {
    float unit_mul =
        uintBitsToFloat(PtrU32RO(cp + uint64_t(VTQ_TRELLIS_CODEC_OFF_TAB_UNIT)).v[0]) *
        uintBitsToFloat(PtrU32RO(cp + uint64_t(VTQ_TRELLIS_CODEC_OFF_USB_UNIT)).v[0]);
    if (tid < 8u) {
        s_vtq_gain[tid] =
            uintBitsToFloat(PtrU32RO(cp + uint64_t(VTQ_TRELLIS_CODEC_OFF_GAIN_F32)).v[tid]) *
            unit_mul;
    }
    if (tid < 16u) {
        s_vtq_ham[tid] = uint8_t(vtq_ham_cw8(tid));
    }
    uint lut_len = nl << (k_bits - 1u);
    if ((tid << 2u) < lut_len) {
        uint w4 = PtrU32RO(cp + uint64_t(VTQ_TRELLIS_CODEC_OFF_SIGNED_LUT)).v[tid];
        uint base_i = tid << 2u;
        s_vtq_lut[base_i + 0u] = float(int(w4 << 24u) >> 24);
        s_vtq_lut[base_i + 1u] = float(int(w4 << 16u) >> 24);
        s_vtq_lut[base_i + 2u] = float(int(w4 << 8u) >> 24);
        s_vtq_lut[base_i + 3u] = float(int(w4) >> 24);
    }
}

/* Fast SMEM-assisted 16-bit LSB mask (zero bank conflicts on 16-byte s_vtq_ham). */
uint vtq_lsb16_fast_u32(uint64_t lsb_plane, uint frac_kind, uint g, uint r) {
    PtrU8RO p = PtrU8RO(lsb_plane);
    if (frac_kind == kVtqFracGosset84) {
        uint hb = uint(p.v[(g << 4u) + r]);
        return (uint(s_vtq_ham[hb & 0x0Fu]) << 8u) | uint(s_vtq_ham[hb >> 4u]);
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

/* Flat back-to-back LDG.128 16-column byte-packed `u` extractor covering ALL 20 nl==16 formats.
 * Single inlined vtq_lsb16_fast_u32 + zero branches between global eo loads. */
uvec4 vtq_unpack_u16_swar(uint64_t st, uint g, uint r, uint odd, uint p, uint eo_off,
                          uint k_bits, uint frac_kind, uint u_layout) {
    uvec4 u4 = uvec4(0u);
    uint lsb_off = 0u;
    if (u_layout == kVtqUGeneralEoLsb) {
        if (k_bits == 3u) {
            uvec4 e1 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
            if (frac_kind == kVtqFracPlain) {
                uvec4 e0 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
                return (((e1 >> p) & 0x01010101u) << 1u) | ((e0 >> p) & 0x01010101u);
            }
            u4 = ((e1 >> p) & 0x01010101u) << 1u;
            lsb_off = 1024u;
        } else if (k_bits == 4u) {
            uvec4 e2 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
            uvec4 e1 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
            u4 = (((e2 >> p) & 0x01010101u) << 2u) | (((e1 >> p) & 0x01010101u) << 1u);
            lsb_off = 1536u;
        } else if (k_bits == 5u) {
            uvec4 e3 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
            uvec4 e2 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
            uvec4 e1 = PtrU32v4RO(st + uint64_t(1536u + eo_off)).v[0];
            u4 = (((e3 >> p) & 0x01010101u) << 3u) | (((e2 >> p) & 0x01010101u) << 2u) |
                 (((e1 >> p) & 0x01010101u) << 1u);
            lsb_off = 2048u;
        } else { /* k_bits == 6u */
            uvec4 e4 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
            uvec4 e3 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
            u4 = (((e4 >> p) & 0x01010101u) << 4u) | (((e3 >> p) & 0x01010101u) << 3u);
            uvec4 e2 = PtrU32v4RO(st + uint64_t(1536u + eo_off)).v[0];
            uvec4 e1 = PtrU32v4RO(st + uint64_t(2048u + eo_off)).v[0];
            u4 |= (((e2 >> p) & 0x01010101u) << 2u) | (((e1 >> p) & 0x01010101u) << 1u);
            lsb_off = 2560u;
        }
    } else if (u_layout == kVtqULsbOnly) {
        lsb_off = 512u;
    } else if (u_layout == kVtqUEo1) {
        return (PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0] >> p) & 0x01010101u;
    } else if (u_layout == kVtqUEoU2) {
        uint u2_off = (g << 6u) + ((r >> 3u) << 5u) + (odd << 4u);
        uint k2sh = ((r >> 1u) & 3u) << 1u;
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 u2v = PtrU32v4RO(st + uint64_t(1024u + u2_off)).v[0];
        return (((eo2 >> p) & 0x01010101u) << 2u) | ((u2v >> k2sh) & 0x03030303u);
    } else if (u_layout == kVtqUEoU2Eo) {
        uint u2_off = (g << 6u) + ((r >> 3u) << 5u) + (odd << 4u);
        uint k2sh = ((r >> 1u) & 3u) << 1u;
        uvec4 eo3 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 u2v = PtrU32v4RO(st + uint64_t(1024u + u2_off)).v[0];
        uvec4 eo2 = PtrU32v4RO(st + uint64_t(2048u + eo_off)).v[0];
        return (((eo3 >> p) & 0x01010101u) << 3u) | (((eo2 >> p) & 0x01010101u) << 2u) |
               ((u2v >> k2sh) & 0x03030303u);
    } else { /* kVtqUEoU4 */
        uint u4_off = (g << 7u) + ((r >> 2u) << 5u) + (odd << 4u);
        uint k4sh = ((r >> 1u) & 1u) << 2u;
        uvec4 eo4 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
        uvec4 u4v = PtrU32v4RO(st + uint64_t(1024u + u4_off)).v[0];
        return (((eo4 >> p) & 0x01010101u) << 4u) | ((u4v >> k4sh) & 0x0F0F0F0Fu);
    }
    if (frac_kind == kVtqFracPlain) {
        return u4 | ((PtrU32v4RO(st + uint64_t(lsb_off + eo_off)).v[0] >> p) & 0x01010101u);
    }
    return u4 | vtq_spread_lsb16_u4(vtq_lsb16_fast_u32(st + uint64_t(lsb_off), frac_kind, g, r));
}

#endif /* VTQ_NEED_SWAR_DOT_F32 || VTQ_NEED_SWAR_DECODE_F16 */

#if defined(VTQ_NEED_SWAR_DOT_F32)

/* Direct SWAR 4-weight LUT index builders for the 3 hottest formats (VTQ_300, k=4 frac, k=5 frac). */
uint vtq_swar_idx4_k3_plain(uint lb0, uint lb1, uint lb2, uint lb3,
                            uint w_e1, uint w_e0, uint p, uint sh0) {
    return ((w_e0 >> p) & 0x01010101u) | (((w_e1 >> p) & 0x01010101u) << 1u) |
           (((((lb0 >> sh0) & 0xFu) * 0x08040201u) >> 1u) & 0x04040404u) |
           ((((lb1 >> sh0) & 0xFu) * 0x08040201u) & 0x08080808u) |
           ((((lb2 >> sh0) & 0xFu) * 0x10080402u) & 0x10101010u) |
           ((((lb3 >> sh0) & 0xFu) * 0x20100804u) & 0x20202020u);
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

/* Unified 16-weight SWAR F32 dot product covering ALL 20 nl==16 VTQ formats (9-XOR Galois).
 * Dedicated direct paths for VTQ_300 (k=3 PLAIN), k=4 frac, k=5 frac + unified path for all others. */
float vtq_swar_dot16_f32(uint64_t st, uint g, uint r, uint odd, uint p, uint eo_off,
                         uint k_bits, uint frac_kind, uint u_layout,
                         uint w_cur, uint lane_prev, PtrF32v4RO xp) {
    float d0 = 0.0f;
    if (u_layout == kVtqUGeneralEoLsb) {
        if (k_bits == 3u && frac_kind == kVtqFracPlain) {
            uvec4 eo1 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
            uvec4 eo0 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
            uint w_prev = subgroupShuffle(w_cur, lane_prev);
            uint lb0, lb1, lb2, lb3;
            vtq_galois_swar16_nl16(((w_prev & 0x1FFu) << 16u) | w_cur, lb0, lb1, lb2, lb3);
            [[unroll]] for (uint q = 0u; q < 4u; ++q) {
                uint idx4 = vtq_swar_idx4_k3_plain(lb0, lb1, lb2, lb3, eo1[q], eo0[q], p,
                                                   12u - (q << 2u));
                d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
            }
            return d0;
        }
        if (k_bits == 4u && frac_kind != kVtqFracPlain) {
            uvec4 eo2 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
            uvec4 eo1 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
            uint lsb16 = vtq_lsb16_fast_u32(st + 1536ul, frac_kind, g, r);
            uint w_prev = subgroupShuffle(w_cur, lane_prev);
            uint lb0, lb1, lb2, lb3;
            vtq_galois_swar16_nl16(((w_prev & 0x1FFu) << 16u) | w_cur, lb0, lb1, lb2, lb3);
            [[unroll]] for (uint q = 0u; q < 4u; ++q) {
                uint idx4 = vtq_swar_idx4_k4(lb0, lb1, lb2, lb3, lsb16, eo2[q], eo1[q], p,
                                             12u - (q << 2u));
                d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
            }
            return d0;
        }
        if (k_bits == 5u && frac_kind != kVtqFracPlain) {
            uvec4 eo3 = PtrU32v4RO(st + uint64_t(512u + eo_off)).v[0];
            uvec4 eo2 = PtrU32v4RO(st + uint64_t(1024u + eo_off)).v[0];
            uvec4 eo1 = PtrU32v4RO(st + uint64_t(1536u + eo_off)).v[0];
            uint lsb16 = vtq_lsb16_fast_u32(st + 2048ul, frac_kind, g, r);
            uint w_prev = subgroupShuffle(w_cur, lane_prev);
            uint lb0, lb1, lb2, lb3;
            vtq_galois_swar16_nl16(((w_prev & 0x1FFu) << 16u) | w_cur, lb0, lb1, lb2, lb3);
            [[unroll]] for (uint q = 0u; q < 4u; ++q) {
                uint idx4 = vtq_swar_idx4_k5(lb0, lb1, lb2, lb3, lsb16, eo3[q], eo2[q], eo1[q], p,
                                             12u - (q << 2u));
                d0 = vtq_dot4_lut(idx4, xp.v[q], d0);
            }
            return d0;
        }
    }
    uvec4 u_pack = vtq_unpack_u16_swar(st, g, r, odd, p, eo_off, k_bits, frac_kind, u_layout);
    uint w_prev = subgroupShuffle(w_cur, lane_prev);
    uint lb0, lb1, lb2, lb3;
    vtq_galois_swar16_nl16(((w_prev & 0x1FFu) << 16u) | w_cur, lb0, lb1, lb2, lb3);
    if (k_bits <= 5u) {
        uint u_shift = k_bits - 1u;
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint lb4 = vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 12u - (q << 2u));
            d0 = vtq_dot4_lut((lb4 << u_shift) | u_pack[q], xp.v[q], d0);
        }
    } else {
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint lb4 = vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 12u - (q << 2u));
            d0 = vtq_dot4_lut9(lb4, u_pack[q], xp.v[q], d0);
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

/* Fast-path 16-weight low-register SWAR F16 decode covering ALL 20 nl==16 VTQ formats.
 * Issues ALL super-tile global loads (cg, hdr, eo/lsb) BEFORE subgroupShuffle(w_cur, lane_prev)! */
void vtq_decode_sub16_fast_f16(uint64_t st, uint g, uint r, uint odd, uint p,
                               uint cg_u32_off, uint eo_off, float usb_f,
                               uint hdr_off, uint h_bits, uint k_bits, uint frac_kind,
                               uint u_layout, uint lane_prev,
                               out uvec4 out0, out uvec4 out1) {
    uint w32 = PtrU32RO(st + uint64_t(cg_u32_off)).v[0];
    uint g_idx = vtq_read_hdr_g_idx_u32(st, hdr_off, h_bits, g, r);
    uvec4 u_pack = vtq_unpack_u16_swar(st, g, r, odd, p, eo_off, k_bits, frac_kind, u_layout);

    uint w_cur = (w32 >> (odd << 4u)) & 0xFFFFu;
    uint w_prev = subgroupShuffle(w_cur, lane_prev);
    uint lb0, lb1, lb2, lb3;
    vtq_galois_swar16_nl16(((w_prev & 0x1FFu) << 16u) | w_cur, lb0, lb1, lb2, lb3);
    float scale = s_vtq_gain[g_idx] * usb_f;

    uvec2 p0, p1, p2, p3;
    if (k_bits <= 5u) {
        uint u_shift = k_bits - 1u;
        p0 = vtq_lut4_pack_f16((vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 12u) << u_shift) | u_pack.x, scale);
        p1 = vtq_lut4_pack_f16((vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 8u)  << u_shift) | u_pack.y, scale);
        p2 = vtq_lut4_pack_f16((vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 4u)  << u_shift) | u_pack.z, scale);
        p3 = vtq_lut4_pack_f16((vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 0u)  << u_shift) | u_pack.w, scale);
    } else {
        p0 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 12u), u_pack.x, scale);
        p1 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 8u),  u_pack.y, scale);
        p2 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 4u),  u_pack.z, scale);
        p3 = vtq_lut4_pack_f16_k6(vtq_swar_lb4_nl16(lb0, lb1, lb2, lb3, 0u),  u_pack.w, scale);
    }
    out0 = uvec4(p0.x, p0.y, p1.x, p1.y);
    out1 = uvec4(p2.x, p2.y, p3.x, p3.y);
}

/* General uniform-slice 16-weight F16 decode fallback (K-tails, unaligned, or nl != 16). */
void vtq_decode_sub16_unif_f16(uint64_t cp, uint64_t st, uint g, uint r, uint col_base, uint x_cols,
                               bool full_sub, uint k_bits, uint frac_kind, uint nl, uint h_bits,
                               uint u_layout, uint st_bytes, uint hdr_off,
                               out uvec4 out0, out uvec4 out1) {
    PtrU8RO cp_p = PtrU8RO(cp);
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
    float unit_mul =
        uintBitsToFloat(vtq_read_u32_le(cp, VTQ_TRELLIS_CODEC_OFF_TAB_UNIT)) *
        uintBitsToFloat(vtq_read_u32_le(cp, VTQ_TRELLIS_CODEC_OFF_USB_UNIT));
    float scale =
        uintBitsToFloat(vtq_read_u32_le(cp, VTQ_TRELLIS_CODEC_OFF_GAIN_F32 + (g_idx << 2u))) *
        (float(uint(st_p.v[st_bytes - 16u + r])) * unit_mul);

    out0 = uvec4(0u);
    out1 = uvec4(0u);
    uint u_shift = k_bits - 1u;
    [[dont_unroll]] for (uint q = 0u; q < 4u; ++q) {
        vec4 f4 = vec4(0.0f);
        [[dont_unroll]] for (uint k = 0u; k < 4u; ++k) {
            uint j = (q << 2u) + k;
            if (full_sub || col_base + j < x_cols) {
                uint lb = vtq_galois_label((bits25 >> (15u - j)) & 0x3FFu, nl);
                uint u = vtq_unpack_u(st, k_bits, frac_kind, u_layout, g, r, j);
                uint sb_u = uint(cp_p.v[VTQ_TRELLIS_CODEC_OFF_SIGNED_LUT + ((lb << u_shift) | u)]);
                f4[k] = float(int(sb_u << 24u) >> 24) * scale;
            }
        }
        uint p01 = packHalf2x16(f4.xy);
        uint p23 = packHalf2x16(f4.zw);
        if (q < 2u) { out0[q * 2u + 0u] = p01; out0[q * 2u + 1u] = p23; }
        else        { out1[(q - 2u) * 2u + 0u] = p01; out1[(q - 2u) * 2u + 1u] = p23; }
    }
}

/* Fallback per-row decode when the tile window spans multiple slices or unaligned slice start. */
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
            uint64_t st = w_data + uint64_t(sl_off) +
                          (uint64_t(local_bg) * uint64_t(nsb) + uint64_t(sb)) * uint64_t(st_bytes);
            vtq_decode_sub16_unif_f16(cp, st, g, r_st, col_base, x_cols, full_sub, k_bits,
                                      frac_kind, nl, h_bits, u_layout, st_bytes, hdr_off,
                                      out0, out1);
            return;
        }
    }
}

#endif /* VTQ_NEED_SWAR_DECODE_F16 */
