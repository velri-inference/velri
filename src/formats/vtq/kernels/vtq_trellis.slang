// Standalone SPIR-V 1.6 `.vtq` Trellis 16x256 Decode & Prefill Dequant Kernels.
// Zero imports from `velri-lib` internals; registered externally via `velri_ext_op_desc`.
#include "vtq_trellis_constants.h"

static const uint kVtqSuperRows = VTQ_TRELLIS_SUPER_ROWS_VAL;
static const uint kVtqTileCols = VTQ_TRELLIS_TILE_COLS_VAL;
static const uint kVtqCodecStride = VTQ_TRELLIS_CODEC_STRIDE_VAL;

static const uint kVtqFracPlain = VTQ_TRELLIS_FRAC_PLAIN_VAL;
static const uint kVtqFracGosset84 = VTQ_TRELLIS_FRAC_GOSSET84_VAL;
static const uint kVtqFracD4 = VTQ_TRELLIS_FRAC_D4_VAL;
static const uint kVtqFracD4Eq = VTQ_TRELLIS_FRAC_D4_EQ_VAL;

static const uint kVtqULsbOnly = VTQ_TRELLIS_U_LSB_ONLY_VAL;
static const uint kVtqUEo1 = VTQ_TRELLIS_U_EO1_VAL;
static const uint kVtqUEoU2 = VTQ_TRELLIS_U_EO_U2_VAL;
static const uint kVtqUEoU2Eo = VTQ_TRELLIS_U_EO_U2_EO_VAL;
static const uint kVtqUEoU4 = VTQ_TRELLIS_U_EO_U4_VAL;
static const uint kVtqUGeneralEoLsb = VTQ_TRELLIS_U_GENERAL_EO_LSB_VAL;

uint vtq_ham_cw8(uint nib) {
    uint cw = ((nib & 1u) != 0u) ? 0xFFu : 0u;
    if ((nib & 2u) != 0u) cw ^= 0xF0u;
    if ((nib & 4u) != 0u) cw ^= 0xCCu;
    if ((nib & 8u) != 0u) cw ^= 0xAAu;
    return cw;
}

uint vtq_read_u32_le(Ptr<uint8_t, Access.Read> p, uint off) {
    return uint(p[off]) | (uint(p[off + 1u]) << 8u) |
           (uint(p[off + 2u]) << 16u) | (uint(p[off + 3u]) << 24u);
}

float vtq_read_d_row(Ptr<uint8_t, Access.Read> d_row, uint row_idx, bool is_f16) {
    if (is_f16) {
        uint64_t off = uint64_t(row_idx) * 2u;
        uint bits = uint(d_row[off]) | (uint(d_row[off + 1u]) << 8u);
        return f16tof32(bits);
    }
    uint64_t off = uint64_t(row_idx) * 4u;
    uint bits = uint(d_row[off]) | (uint(d_row[off + 1u]) << 8u) |
                (uint(d_row[off + 2u]) << 16u) | (uint(d_row[off + 3u]) << 24u);
    return asfloat(bits);
}

float4 vtq_load_f32x4(Ptr<float, Access.Read> base, uint col) {
    return float4(base[col + 0u], base[col + 1u], base[col + 2u], base[col + 3u]);
}

struct VtqTrellisLinearArgs {
    Ptr<float, Access.Read> x;
    Ptr<uint8_t, Access.Read> w_data;
    Ptr<float, Access.Read> bias;
    Ptr<uint8_t, Access.Read> d_row;
    Ptr<uint, Access.Read> slices;
    Ptr<uint8_t, Access.Read> codecs;
    Ptr<float> y;
    uint rows;
    uint orig_m;
    uint padded_m;
    uint x_cols;
    uint padded_k;
    uint x_stride;
    uint y_stride;
    uint num_slices;
    uint slice_cols;
    uint flags; // bit 0: has_bias, bit 1: d_row_is_f16
};

struct VtqTrellisDequantArgs {
    Ptr<uint8_t, Access.Read> w_data;
    Ptr<uint8_t, Access.Read> d_row;
    Ptr<uint, Access.Read> slices;
    Ptr<uint8_t, Access.Read> codecs;
    Ptr<half> w_f16_out;
    uint orig_m;
    uint padded_m;
    uint padded_k;
    uint num_slices;
    uint slice_cols;
    uint d_row_is_f16;
};

struct VtqTrellisGatherArgs {
    Ptr<int, Access.Read> ids;
    Ptr<uint8_t, Access.Read> w_data;
    Ptr<uint8_t, Access.Read> d_row;
    Ptr<uint, Access.Read> slices;
    Ptr<uint8_t, Access.Read> codecs;
    Ptr<float> y;
    uint rows;
    uint orig_m;
    uint padded_k;
    uint y_stride;
    uint num_slices;
    uint slice_cols;
    uint d_row_is_f16;
};

groupshared float s_vtq_red[16][17];
groupshared float s_vtq_lut[512];
groupshared uint s_vtq_galois[1024];
groupshared uint s_vtq_meta[10];
groupshared float s_vtq_gain[8];
groupshared float s_vtq_unit;

uint vtq_parity10(uint x) {
    x ^= x >> 8u;
    x ^= x >> 4u;
    x ^= x >> 2u;
    x ^= x >> 1u;
    return x & 1u;
}

uint vtq_galois_label(uint st, uint nl) {
    uint lb = (st & 1u) | (vtq_parity10(st & 0x2CEu) << 1u);
    if (nl == 16u) {
        lb |= (vtq_parity10(st & 0x050u) << 2u) | (vtq_parity10(st & 0x3B6u) << 3u);
    } else if (nl == 8u) {
        lb |= (vtq_parity10(st & 0x39Cu) << 2u);
    }
    return lb;
}

uint vtq_unpack_eo(Ptr<uint8_t, Access.Read> plane, uint g, uint r, uint j) {
    uint odd = r & 1u;
    uint p = r >> 1u;
    return (uint(plane[(g << 5u) + (odd << 4u) + j]) >> p) & 1u;
}

uint vtq_unpack_u2(Ptr<uint8_t, Access.Read> plane, uint g, uint r, uint j) {
    uint hp = r >> 3u;
    uint odd = r & 1u;
    uint k2 = (r >> 1u) & 3u;
    return (uint(plane[(g << 6u) + (hp << 5u) + (odd << 4u) + j]) >> (k2 << 1u)) & 3u;
}

uint vtq_unpack_u4(Ptr<uint8_t, Access.Read> plane, uint g, uint r, uint j) {
    uint qp = r >> 2u;
    uint odd = r & 1u;
    uint k4 = (r >> 1u) & 1u;
    return (uint(plane[(g << 7u) + (qp << 5u) + (odd << 4u) + j]) >> (k4 << 2u)) & 15u;
}

uint vtq_unpack_lsb(Ptr<uint8_t, Access.Read> plane, uint frac_kind, uint g, uint r, uint j) {
    if (frac_kind == kVtqFracPlain) {
        return vtq_unpack_eo(plane, g, r, j);
    }
    if (frac_kind == kVtqFracGosset84) {
        uint hb = uint(plane[(g << 4u) + r]);
        uint nib = (j < 8u) ? (hb & 0x0Fu) : (hb >> 4u);
        uint cw = vtq_ham_cw8(nib);
        return (cw >> (7u - (j & 7u))) & 1u;
    }
    uint byte_idx = (g << 3u) + (r >> 1u);
    uint bit_idx = ((r & 1u) << 2u) | (j >> 2u);
    if (frac_kind == kVtqFracD4) {
        uint t = j & 3u;
        if (t < 3u) {
            return (uint(plane[128u * t + byte_idx]) >> bit_idx) & 1u;
        }
        uint xored = uint(plane[byte_idx]) ^ uint(plane[128u + byte_idx]) ^ uint(plane[256u + byte_idx]);
        return (xored >> bit_idx) & 1u;
    }
    return (uint(plane[byte_idx]) >> bit_idx) & 1u;
}

uint vtq_unpack_u(Ptr<uint8_t, Access.Read> st, uint k_bits, uint frac_kind, uint u_layout,
                  uint g, uint r, uint j) {
    if (u_layout == kVtqULsbOnly) {
        return vtq_unpack_lsb(st + 512u, frac_kind, g, r, j);
    }
    if (u_layout == kVtqUEo1) {
        return vtq_unpack_eo(st + 512u, g, r, j);
    }
    if (u_layout == kVtqUEoU2) {
        return (vtq_unpack_eo(st + 512u, g, r, j) << 2u) | vtq_unpack_u2(st + 1024u, g, r, j);
    }
    if (u_layout == kVtqUEoU2Eo) {
        return (vtq_unpack_eo(st + 512u, g, r, j) << 3u) |
               (vtq_unpack_eo(st + 2048u, g, r, j) << 2u) | vtq_unpack_u2(st + 1024u, g, r, j);
    }
    if (u_layout == kVtqUEoU4) {
        return (vtq_unpack_eo(st + 512u, g, r, j) << 4u) | vtq_unpack_u4(st + 1024u, g, r, j);
    }
    uint u = vtq_unpack_eo(st + 512u, g, r, j) << (k_bits - 2u);
    uint off = 1024u;
    for (int bit = int(k_bits) - 3; bit >= 1; --bit) {
        u |= vtq_unpack_eo(st + off, g, r, j) << uint(bit);
        off += 512u;
    }
    u |= vtq_unpack_lsb(st + off, frac_kind, g, r, j);
    return u;
}

void vtq_load_band_smem(uint tid, uint band_r0, uint orig_m, Ptr<uint, Access.Read> slices,
                        uint num_slices, uint slice_cols, Ptr<uint8_t, Access.Read> codecs) {
    if (tid == 0u) {
        uint band_r1 = min(orig_m, band_r0 + kVtqSuperRows);
        uint unif = 0u;
        uint sl_r0 = 0u, sl_fi = 0u, sl_off = 0u;
        for (uint s = 0u; s < num_slices; ++s) {
            uint base = s * slice_cols;
            uint r0 = slices[base + 0u];
            uint r1 = slices[base + 1u];
            if (band_r0 >= r0 && band_r1 <= r1 && ((band_r0 - r0) & 15u) == 0u) {
                unif = 1u;
                sl_r0 = r0;
                sl_fi = slices[base + 2u];
                sl_off = slices[base + 3u];
                break;
            }
        }
        s_vtq_meta[0] = unif;
        s_vtq_meta[1] = sl_r0;
        s_vtq_meta[2] = sl_fi;
        s_vtq_meta[3] = sl_off;
        if (unif != 0u) {
            Ptr<uint8_t, Access.Read> cp = codecs + uint64_t(sl_fi) * uint64_t(kVtqCodecStride);
            s_vtq_meta[4] = uint(cp[VTQ_TRELLIS_CODEC_OFF_K_BITS]);
            s_vtq_meta[5] = uint(cp[VTQ_TRELLIS_CODEC_OFF_FRAC_KIND]);
            s_vtq_meta[6] = uint(cp[VTQ_TRELLIS_CODEC_OFF_NL]);
            s_vtq_meta[7] = uint(cp[VTQ_TRELLIS_CODEC_OFF_H_BITS]);
            s_vtq_meta[8] = uint(cp[VTQ_TRELLIS_CODEC_OFF_U_LAYOUT]);
            s_vtq_meta[9] = uint(cp[VTQ_TRELLIS_CODEC_OFF_ST_BYTES]) |
                            (uint(cp[VTQ_TRELLIS_CODEC_OFF_ST_BYTES + 1u]) << 8u);
            float tab_u = asfloat(vtq_read_u32_le(cp, VTQ_TRELLIS_CODEC_OFF_TAB_UNIT));
            float usb_u = asfloat(vtq_read_u32_le(cp, VTQ_TRELLIS_CODEC_OFF_USB_UNIT));
            s_vtq_unit = tab_u * usb_u;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (s_vtq_meta[0] != 0u) {
        uint sl_fi = s_vtq_meta[2];
        uint k_bits = s_vtq_meta[4];
        uint nl = s_vtq_meta[6];
        uint u_cnt = 1u << (k_bits - 1u);
        uint lut_len = nl * u_cnt;
        Ptr<uint8_t, Access.Read> cp = codecs + uint64_t(sl_fi) * uint64_t(kVtqCodecStride);

        if (tid < 8u) {
            s_vtq_gain[tid] = asfloat(vtq_read_u32_le(cp, VTQ_TRELLIS_CODEC_OFF_GAIN_F32 + (tid << 2u)));
        }
        [ForceUnroll] for (uint k = 0u; k < 2u; ++k) {
            uint idx = tid + k * 256u;
            if (idx < lut_len) {
                uint sb_u = uint(cp[VTQ_TRELLIS_CODEC_OFF_SIGNED_LUT + idx]);
                s_vtq_lut[idx] = float(int(sb_u << 24u) >> 24);
            }
        }
        [ForceUnroll] for (uint k = 0u; k < 4u; ++k) {
            uint st_idx = tid + k * 256u;
            s_vtq_galois[st_idx] = vtq_galois_label(st_idx, nl) * u_cnt;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")] [numthreads(256, 1, 1)]
void vtq_trellis_linear_f32(uniform VtqTrellisLinearArgs a, uint3 gtid : SV_GroupThreadID,
                            uint3 gid : SV_GroupID) {
    uint tid = gtid.x;
    uint g = tid >> 4u;
    uint r = tid & 15u;
    uint band_r0 = gid.x * kVtqSuperRows;
    uint row_idx = band_r0 + r;
    uint t0 = gid.y * 4u;
    if (t0 >= a.rows) return;
    uint n_tok = min(4u, a.rows - t0);

    vtq_load_band_smem(tid, band_r0, a.orig_m, a.slices, a.num_slices, a.slice_cols, a.codecs);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (row_idx < a.orig_m) {
        Ptr<float, Access.Read> xr0 = a.x + uint64_t(t0) * uint64_t(a.x_stride);
        Ptr<float, Access.Read> xr1 = (n_tok > 1u) ? (xr0 + uint64_t(a.x_stride)) : xr0;
        Ptr<float, Access.Read> xr2 = (n_tok > 2u) ? (xr1 + uint64_t(a.x_stride)) : xr0;
        Ptr<float, Access.Read> xr3 = (n_tok > 3u) ? (xr2 + uint64_t(a.x_stride)) : xr0;
        uint nsb = a.padded_k >> 8u;

        if (s_vtq_meta[0] != 0u) {
            uint local_bg = (band_r0 - s_vtq_meta[1]) >> 4u;
            uint sl_off = s_vtq_meta[3];
            uint k_bits = s_vtq_meta[4];
            uint frac_kind = s_vtq_meta[5];
            uint h_bits = s_vtq_meta[7];
            uint u_layout = s_vtq_meta[8];
            uint st_bytes = s_vtq_meta[9];
            uint hdr_off = st_bytes - 16u - (h_bits << 5u);
            float unit_mul = s_vtq_unit;
            uint prev_r = (r + 15u) & 15u;
            uint64_t bg_byte_off = uint64_t(sl_off) + uint64_t(local_bg) * uint64_t(nsb) * uint64_t(st_bytes);

            for (uint sb = 0u; sb < nsb; ++sb) {
                uint col_base = (sb << 8u) + (g << 4u);
                if (col_base >= a.x_cols) break;
                bool full_sub = (col_base + 16u <= a.x_cols);

                Ptr<uint8_t, Access.Read> st = a.w_data + bg_byte_off + uint64_t(sb) * uint64_t(st_bytes);
                Ptr<uint8_t, Access.Read> cg = st + (g << 5u);
                uint w_prev = uint(cg[prev_r * 2u]) | (uint(cg[prev_r * 2u + 1u]) << 8u);
                uint w_cur = uint(cg[r * 2u]) | (uint(cg[r * 2u + 1u]) << 8u);
                uint state = w_prev & 0x1FFu;

                uint g_idx = 0u;
                for (uint hb = 0u; hb < h_bits; ++hb) {
                    uint pos = hdr_off + (g * h_bits + hb) * 2u;
                    uint hw = uint(st[pos]) | (uint(st[pos + 1u]) << 8u);
                    g_idx |= ((hw >> r) & 1u) << hb;
                }
                float scale = s_vtq_gain[g_idx] * (float(st[st_bytes - 16u + r]) * unit_mul);

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if (full_sub) {
                    [ForceUnroll] for (uint q4 = 0u; q4 < 4u; ++q4) {
                        uint c0 = col_base + (q4 << 2u);
                        float4 wv;
                        [ForceUnroll] for (uint k = 0u; k < 4u; ++k) {
                            uint j = (q4 << 2u) + k;
                            uint bit = (w_cur >> (15u - j)) & 1u;
                            state = ((state << 1u) | bit) & 0x3FFu;
                            uint u = vtq_unpack_u(st, k_bits, frac_kind, u_layout, g, r, j);
                            wv[k] = s_vtq_lut[s_vtq_galois[state] + u];
                        }
                        d0 += dot(wv, vtq_load_f32x4(xr0, c0));
                        if (n_tok > 1u) d1 += dot(wv, vtq_load_f32x4(xr1, c0));
                        if (n_tok > 2u) d2 += dot(wv, vtq_load_f32x4(xr2, c0));
                        if (n_tok > 3u) d3 += dot(wv, vtq_load_f32x4(xr3, c0));
                    }
                } else {
                    for (uint j = 0u; j < 16u; ++j) {
                        uint bit = (w_cur >> (15u - j)) & 1u;
                        state = ((state << 1u) | bit) & 0x3FFu;
                        uint col = col_base + j;
                        if (col < a.x_cols) {
                            uint u = vtq_unpack_u(st, k_bits, frac_kind, u_layout, g, r, j);
                            float wv = s_vtq_lut[s_vtq_galois[state] + u];
                            d0 = fma(wv, xr0[col], d0);
                            if (n_tok > 1u) d1 = fma(wv, xr1[col], d1);
                            if (n_tok > 2u) d2 = fma(wv, xr2[col], d2);
                            if (n_tok > 3u) d3 = fma(wv, xr3[col], d3);
                        }
                    }
                }
                acc[0] = fma(d0, scale, acc[0]);
                if (n_tok > 1u) acc[1] = fma(d1, scale, acc[1]);
                if (n_tok > 2u) acc[2] = fma(d2, scale, acc[2]);
                if (n_tok > 3u) acc[3] = fma(d3, scale, acc[3]);
            }
        } else {
            uint found = 0u, sl_r0 = 0u, sl_fi = 0u, sl_off = 0u;
            for (uint s = 0u; s < a.num_slices; ++s) {
                uint base = s * a.slice_cols;
                uint r0 = a.slices[base + 0u];
                uint r1 = a.slices[base + 1u];
                if (row_idx >= r0 && row_idx < r1) {
                    sl_r0 = r0; sl_fi = a.slices[base + 2u]; sl_off = a.slices[base + 3u];
                    found = 1u;
                    break;
                }
            }
            if (found != 0u) {
                uint local_r = row_idx - sl_r0;
                uint local_bg = local_r >> 4u;
                uint r_st = local_r & 15u;
                uint prev_r = (r_st + 15u) & 15u;
                Ptr<uint8_t, Access.Read> cp = a.codecs + uint64_t(sl_fi) * uint64_t(kVtqCodecStride);
                uint k_bits = uint(cp[0]);
                uint frac_kind = uint(cp[1]);
                uint nl = uint(cp[2]);
                uint h_bits = uint(cp[3]);
                uint u_layout = uint(cp[5]);
                uint st_bytes = uint(cp[6]) | (uint(cp[7]) << 8u);
                uint hdr_off = uint(cp[8]) | (uint(cp[9]) << 8u);
                uint u_cnt = 1u << (k_bits - 1u);
                float unit_mul = asfloat(vtq_read_u32_le(cp, 12u)) * asfloat(vtq_read_u32_le(cp, 20u));
                uint64_t bg_byte_off = uint64_t(sl_off) + uint64_t(local_bg) * uint64_t(nsb) * uint64_t(st_bytes);
                for (uint sb = 0u; sb < nsb; ++sb) {
                    uint col_base = (sb << 8u) + (g << 4u);
                    if (col_base >= a.x_cols) break;
                    Ptr<uint8_t, Access.Read> st = a.w_data + bg_byte_off + uint64_t(sb) * uint64_t(st_bytes);
                    Ptr<uint8_t, Access.Read> cg = st + (g << 5u);
                    uint w_prev = uint(cg[prev_r * 2u]) | (uint(cg[prev_r * 2u + 1u]) << 8u);
                    uint w_cur = uint(cg[r_st * 2u]) | (uint(cg[r_st * 2u + 1u]) << 8u);
                    uint state = w_prev & 0x1FFu;
                    uint g_idx = 0u;
                    for (uint hb = 0u; hb < h_bits; ++hb) {
                        uint pos = hdr_off + (g * h_bits + hb) * 2u;
                        uint hw = uint(st[pos]) | (uint(st[pos + 1u]) << 8u);
                        g_idx |= ((hw >> r_st) & 1u) << hb;
                    }
                    float scale = asfloat(vtq_read_u32_le(cp, 32u + (g_idx << 2u))) *
                                  (float(st[st_bytes - 16u + r_st]) * unit_mul);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) {
                        uint bit = (w_cur >> (15u - j)) & 1u;
                        state = ((state << 1u) | bit) & 0x3FFu;
                        uint col = col_base + j;
                        if (col < a.x_cols) {
                            uint lb = vtq_galois_label(state, nl);
                            uint u = vtq_unpack_u(st, k_bits, frac_kind, u_layout, g, r_st, j);
                            uint sb_u = uint(cp[128u + lb * u_cnt + u]);
                            float sv = float(int(sb_u << 24u) >> 24);
                            d0 = fma(sv, xr0[col], d0);
                            if (n_tok > 1u) d1 = fma(sv, xr1[col], d1);
                            if (n_tok > 2u) d2 = fma(sv, xr2[col], d2);
                            if (n_tok > 3u) d3 = fma(sv, xr3[col], d3);
                        }
                    }
                    acc[0] = fma(d0, scale, acc[0]);
                    if (n_tok > 1u) acc[1] = fma(d1, scale, acc[1]);
                    if (n_tok > 2u) acc[2] = fma(d2, scale, acc[2]);
                    if (n_tok > 3u) acc[3] = fma(d3, scale, acc[3]);
                }
            }
        }
    }

    float dr_val = 0.0f;
    float bias_val = 0.0f;
    if (tid < kVtqSuperRows) {
        uint out_row = band_r0 + tid;
        if (out_row < a.orig_m) {
            dr_val = vtq_read_d_row(a.d_row, out_row, (a.flags & 2u) != 0u);
            if ((a.flags & 1u) != 0u) bias_val = a.bias[out_row];
        }
    }

    for (uint bt = 0u; bt < n_tok; ++bt) {
        s_vtq_red[r][g] = acc[bt];
        GroupMemoryBarrierWithGroupSync();
        if (tid < kVtqSuperRows) {
            uint out_row = band_r0 + tid;
            if (out_row < a.orig_m) {
                float sum = 0.0f;
                [ForceUnroll] for (uint s = 0u; s < 16u; ++s) {
                    sum += s_vtq_red[tid][s];
                }
                a.y[uint64_t(t0 + bt) * uint64_t(a.y_stride) + uint64_t(out_row)] =
                    fma(sum, dr_val, bias_val);
            }
        }
        if (bt + 1u < n_tok) {
            GroupMemoryBarrierWithGroupSync();
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vtq_trellis_dequant_f16(uniform VtqTrellisDequantArgs a, uint3 gtid : SV_GroupThreadID,
                             uint3 gid : SV_GroupID) {
    uint tid = gtid.x;
    uint g = tid >> 4u;
    uint r = tid & 15u;
    uint band_r0 = gid.x * kVtqSuperRows;
    uint row_idx = band_r0 + r;
    uint sb = gid.y;
    uint nsb = a.padded_k >> 8u;
    if (sb >= nsb) return;

    vtq_load_band_smem(tid, band_r0, a.orig_m, a.slices, a.num_slices, a.slice_cols, a.codecs);
    if (row_idx >= a.orig_m) return;

    float dr = vtq_read_d_row(a.d_row, row_idx, a.d_row_is_f16 != 0u);
    uint col_base = (sb << 8u) + (g << 4u);
    Ptr<half> dst = a.w_f16_out + uint64_t(row_idx) * uint64_t(a.padded_k) + uint64_t(col_base);

    if (s_vtq_meta[0] != 0u) {
        uint local_bg = (band_r0 - s_vtq_meta[1]) >> 4u;
        uint sl_off = s_vtq_meta[3];
        uint k_bits = s_vtq_meta[4];
        uint frac_kind = s_vtq_meta[5];
        uint h_bits = s_vtq_meta[7];
        uint u_layout = s_vtq_meta[8];
        uint st_bytes = s_vtq_meta[9];
        uint hdr_off = st_bytes - 16u - (h_bits << 5u);
        uint prev_r = (r + 15u) & 15u;

        Ptr<uint8_t, Access.Read> st =
            a.w_data + uint64_t(sl_off) +
            (uint64_t(local_bg) * uint64_t(nsb) + uint64_t(sb)) * uint64_t(st_bytes);
        Ptr<uint8_t, Access.Read> cg = st + (g << 5u);
        uint w_prev = uint(cg[prev_r * 2u]) | (uint(cg[prev_r * 2u + 1u]) << 8u);
        uint w_cur = uint(cg[r * 2u]) | (uint(cg[r * 2u + 1u]) << 8u);
        uint state = w_prev & 0x1FFu;

        uint g_idx = 0u;
        for (uint hb = 0u; hb < h_bits; ++hb) {
            uint pos = hdr_off + (g * h_bits + hb) * 2u;
            uint hw = uint(st[pos]) | (uint(st[pos + 1u]) << 8u);
            g_idx |= ((hw >> r) & 1u) << hb;
        }
        float scale = s_vtq_gain[g_idx] * (float(st[st_bytes - 16u + r]) * s_vtq_unit) * dr;
        for (uint j = 0u; j < 16u; ++j) {
            uint bit = (w_cur >> (15u - j)) & 1u;
            state = ((state << 1u) | bit) & 0x3FFu;
            uint u = vtq_unpack_u(st, k_bits, frac_kind, u_layout, g, r, j);
            dst[j] = half(s_vtq_lut[s_vtq_galois[state] + u] * scale);
        }
        return;
    }

    for (uint s = 0u; s < a.num_slices; ++s) {
        uint base = s * a.slice_cols;
        uint r0 = a.slices[base + 0u];
        uint r1 = a.slices[base + 1u];
        if (row_idx >= r0 && row_idx < r1) {
            uint local_r = row_idx - r0;
            uint local_bg = local_r >> 4u;
            uint r_st = local_r & 15u;
            uint prev_r = (r_st + 15u) & 15u;
            uint sl_fi = a.slices[base + 2u];
            uint sl_off = a.slices[base + 3u];
            Ptr<uint8_t, Access.Read> cp = a.codecs + uint64_t(sl_fi) * uint64_t(kVtqCodecStride);
            uint k_bits = uint(cp[0]);
            uint frac_kind = uint(cp[1]);
            uint nl = uint(cp[2]);
            uint h_bits = uint(cp[3]);
            uint u_layout = uint(cp[5]);
            uint st_bytes = uint(cp[6]) | (uint(cp[7]) << 8u);
            uint hdr_off = uint(cp[8]) | (uint(cp[9]) << 8u);
            uint u_cnt = 1u << (k_bits - 1u);
            float unit_mul = asfloat(vtq_read_u32_le(cp, 12u)) * asfloat(vtq_read_u32_le(cp, 20u));
            Ptr<uint8_t, Access.Read> st =
                a.w_data + uint64_t(sl_off) +
                (uint64_t(local_bg) * uint64_t(nsb) + uint64_t(sb)) * uint64_t(st_bytes);
            Ptr<uint8_t, Access.Read> cg = st + (g << 5u);
            uint w_prev = uint(cg[prev_r * 2u]) | (uint(cg[prev_r * 2u + 1u]) << 8u);
            uint w_cur = uint(cg[r_st * 2u]) | (uint(cg[r_st * 2u + 1u]) << 8u);
            uint state = w_prev & 0x1FFu;
            uint g_idx = 0u;
            for (uint hb = 0u; hb < h_bits; ++hb) {
                uint pos = hdr_off + (g * h_bits + hb) * 2u;
                uint hw = uint(st[pos]) | (uint(st[pos + 1u]) << 8u);
                g_idx |= ((hw >> r_st) & 1u) << hb;
            }
            float scale = asfloat(vtq_read_u32_le(cp, 32u + (g_idx << 2u))) *
                          (float(st[st_bytes - 16u + r_st]) * unit_mul) * dr;
            for (uint j = 0u; j < 16u; ++j) {
                uint bit = (w_cur >> (15u - j)) & 1u;
                state = ((state << 1u) | bit) & 0x3FFu;
                uint lb = vtq_galois_label(state, nl);
                uint u = vtq_unpack_u(st, k_bits, frac_kind, u_layout, g, r_st, j);
                uint sb_u = uint(cp[128u + lb * u_cnt + u]);
                float sv = float(int(sb_u << 24u) >> 24);
                dst[j] = half(sv * scale);
            }
            return;
        }
    }
}

// Single-row Trellis Gather (`[T]` token_ids -> `[T, padded_k]` F32 rotated embedding rows).
// Grid: `(padded_k / 256, active_rows, 1)`. All 16 threads decode groups `g = 0..15` in parallel.
[shader("compute")] [numthreads(16, 1, 1)]
void vtq_trellis_gather_f32(uniform VtqTrellisGatherArgs a, uint3 gtid : SV_GroupThreadID,
                            uint3 gid : SV_GroupID) {
    uint g = gtid.x;
    uint sb = gid.x;
    uint t = gid.y;
    uint nsb = a.padded_k >> 8u;
    if (sb >= nsb || t >= a.rows) return;

    uint col_base = (sb << 8u) + (g << 4u);
    Ptr<float> dst = a.y + uint64_t(t) * uint64_t(a.y_stride) + uint64_t(col_base);
    int tok = a.ids[t];
    if (tok < 0 || uint(tok) >= a.orig_m) {
        [ForceUnroll] for (uint j = 0u; j < 16u; ++j) {
            dst[j] = 0.0f;
        }
        return;
    }

    uint row_idx = uint(tok);
    float dr = vtq_read_d_row(a.d_row, row_idx, a.d_row_is_f16 != 0u);
    for (uint s = 0u; s < a.num_slices; ++s) {
        uint base = s * a.slice_cols;
        uint r0 = a.slices[base + 0u];
        uint r1 = a.slices[base + 1u];
        if (row_idx >= r0 && row_idx < r1) {
            uint local_r = row_idx - r0;
            uint local_bg = local_r >> 4u;
            uint r_st = local_r & 15u;
            uint prev_r = (r_st + 15u) & 15u;
            uint sl_fi = a.slices[base + 2u];
            uint sl_off = a.slices[base + 3u];
            Ptr<uint8_t, Access.Read> cp = a.codecs + uint64_t(sl_fi) * uint64_t(kVtqCodecStride);
            uint k_bits = uint(cp[0]);
            uint frac_kind = uint(cp[1]);
            uint nl = uint(cp[2]);
            uint h_bits = uint(cp[3]);
            uint u_layout = uint(cp[5]);
            uint st_bytes = uint(cp[6]) | (uint(cp[7]) << 8u);
            uint hdr_off = uint(cp[8]) | (uint(cp[9]) << 8u);
            uint u_cnt = 1u << (k_bits - 1u);
            float unit_mul = asfloat(vtq_read_u32_le(cp, 12u)) * asfloat(vtq_read_u32_le(cp, 20u));

            Ptr<uint8_t, Access.Read> st =
                a.w_data + uint64_t(sl_off) +
                (uint64_t(local_bg) * uint64_t(nsb) + uint64_t(sb)) * uint64_t(st_bytes);
            Ptr<uint8_t, Access.Read> cg = st + (g << 5u);
            uint w_prev = uint(cg[prev_r * 2u]) | (uint(cg[prev_r * 2u + 1u]) << 8u);
            uint w_cur = uint(cg[r_st * 2u]) | (uint(cg[r_st * 2u + 1u]) << 8u);
            uint state = w_prev & 0x1FFu;

            uint g_idx = 0u;
            for (uint hb = 0u; hb < h_bits; ++hb) {
                uint pos = hdr_off + (g * h_bits + hb) * 2u;
                uint hw = uint(st[pos]) | (uint(st[pos + 1u]) << 8u);
                g_idx |= ((hw >> r_st) & 1u) << hb;
            }
            float scale = asfloat(vtq_read_u32_le(cp, 32u + (g_idx << 2u))) *
                          (float(st[st_bytes - 16u + r_st]) * unit_mul) * dr;
            for (uint j = 0u; j < 16u; ++j) {
                uint bit = (w_cur >> (15u - j)) & 1u;
                state = ((state << 1u) | bit) & 0x3FFu;
                uint lb = vtq_galois_label(state, nl);
                uint u = vtq_unpack_u(st, k_bits, frac_kind, u_layout, g, r_st, j);
                uint sb_u = uint(cp[128u + lb * u_cnt + u]);
                float sv = float(int(sb_u << 24u) >> 24);
                dst[j] = sv * scale;
            }
            return;
        }
    }
    [ForceUnroll] for (uint j = 0u; j < 16u; ++j) {
        dst[j] = 0.0f;
    }
}
