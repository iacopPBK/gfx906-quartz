// Q4_1 routed experts (the QZ_Q41 build): the GEMV pieces of the decode kernels for
// ffn_{gate,up,down}_exps stored as Q4_1. Each mirrors the lane mapping of the Q8_0 code
// it stands in for, so the surrounding schedules are unchanged:
//   values plane: 16 bytes per block of 32, two groups of 16 values; byte j of a group
//     holds v[j] | v[j + 8] << 4 (repack.h qz_repack_row_q41): a lane's 8 bytes unpack
//     with a mask and a shift into its 16 values in order, the int8 layout of a Q8_0 lane;
//   scale plane: per block an f16 pair (d, m), the value d * q + m with q in 0..15.
// A block's dot with a Q8 activation block (codes a, scale sa) is
//   d * sa * sum(q * a) + m * sa * sum(a),
// and sa * sum(a) is computed once per activation block (q41_asum) into LDS.
// Included inside namespace q40, after qwen4_ref_kernels.h.
#pragma once

#if defined(QZ_Q41)

#define Q41_M 0x0F0F0F0Fu

__device__ __forceinline__ void q41_dm(unsigned int dm, float & d, float & m) {
    d = __half2float(__ushort_as_half((unsigned short) (dm & 0xffffu)));
    m = __half2float(__ushort_as_half((unsigned short) (dm >> 16)));
}

// sum(w * a) over a lane's 16 values: w the lane's 8 nibble bytes, a its 16 activation codes
__device__ __forceinline__ int q41_dot16(unsigned int wx, unsigned int wy, const uint4 a) {
    int d = 0;
    DOT4(d, wx & Q41_M, a.x); DOT4(d, wy & Q41_M, a.y);
    DOT4(d, (wx >> 4) & Q41_M, a.z); DOT4(d, (wy >> 4) & Q41_M, a.w);
    return d;
}

// asm_[b] = as[b] * (sum of block b's 32 codes) for blocks b = t0, t0 + nt, ... < nblk
__device__ __forceinline__ void q41_asum(const int8_t * aq, const float * as, float * asm_, int nblk, int t0, int nt) {
    for (int b = t0; b < nblk; b += nt) {
        const int4 p = *(const int4 *) (aq + b * 32), q = *(const int4 *) (aq + b * 32 + 16);
        int s = 0;
        s = __builtin_amdgcn_sdot4(p.x, 0x01010101, s, false); s = __builtin_amdgcn_sdot4(p.y, 0x01010101, s, false);
        s = __builtin_amdgcn_sdot4(p.z, 0x01010101, s, false); s = __builtin_amdgcn_sdot4(p.w, 0x01010101, s, false);
        s = __builtin_amdgcn_sdot4(q.x, 0x01010101, s, false); s = __builtin_amdgcn_sdot4(q.y, 0x01010101, s, false);
        s = __builtin_amdgcn_sdot4(q.z, 0x01010101, s, false); s = __builtin_amdgcn_sdot4(q.w, 0x01010101, s, false);
        asm_[b] = (float) s * as[b];
    }
}

// The experts' gate and up rows `prow` (K = D = 2048, the wave's 64 lanes: lane l holds
// values 16 l.. of each 1024-value chunk, the Q8_0 pair kernels' mapping) against T
// activation rows (row t at aq + t * D, as / asm_ + t * D / 32). sl[t] < 0 skips row t
// (wave-uniform). Every lane gets the sums; lane 0 writes them.
template <int T>
__device__ __forceinline__ void q41_gu(const qw & G, const qw & U, int64_t prow,
        const int8_t * aq, const float * as, const float * asm_, int lane, const int * sl, float * g, float * u) {
    const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) prow) |
                       ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) prow >> 32)) << 32);
    const int k32 = lane >> 1;
    // a row: D / 2 = 1024 nibble bytes, D / 32 = 64 (d, m) pairs = 256 bytes
    const __amdgpu_buffer_rsrc_t rvg = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr((const char *) G.v) + rb * G.ldv), (short) 0, D / 2, 0x00027000);
    const __amdgpu_buffer_rsrc_t rsg = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr((const char *) G.s) + rb * (D / 8)), (short) 0, D / 8, 0x00027000);
    const __amdgpu_buffer_rsrc_t rvu = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr((const char *) U.v) + rb * U.ldv), (short) 0, D / 2, 0x00027000);
    const __amdgpu_buffer_rsrc_t rsu = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr((const char *) U.s) + rb * (D / 8)), (short) 0, D / 8, 0x00027000);
    unsigned int wg[2][2], wu[2][2], dg[2], du[2];
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        const unsigned int voff = (unsigned int) (c * 512 + lane * 8);
        const unsigned int soff = (unsigned int) ((c * 32 + k32) * 4);
        wg[c][0] = __builtin_amdgcn_raw_buffer_load_b32(rvg, voff, 0, 3);
        wg[c][1] = __builtin_amdgcn_raw_buffer_load_b32(rvg, voff + 4u, 0, 3);
        dg[c] = __builtin_amdgcn_raw_buffer_load_b32(rsg, soff, 0, 3);
        wu[c][0] = __builtin_amdgcn_raw_buffer_load_b32(rvu, voff, 0, 3);
        wu[c][1] = __builtin_amdgcn_raw_buffer_load_b32(rvu, voff + 4u, 0, 3);
        du[c] = __builtin_amdgcn_raw_buffer_load_b32(rsu, soff, 0, 3);
    }
    float fdg[2], fmg[2], fdu[2], fmu[2];
    #pragma unroll
    for (int c = 0; c < 2; c++) { q41_dm(dg[c], fdg[c], fmg[c]); q41_dm(du[c], fdu[c], fmu[c]); }
    #pragma unroll
    for (int t = 0; t < T; t++) {
        if (sl && sl[t] < 0) { g[t] = 0.f; u[t] = 0.f; continue; }
        float a1 = 0.f, a2 = 0.f;
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 a = *(const uint4 *) (aq + t * D + c * 1024 + lane * 16);
            const float sa = as[t * (D / 32) + c * 32 + k32], am = asm_[t * (D / 32) + c * 32 + k32];
            int d1 = q41_dot16(wg[c][0], wg[c][1], a);
            int d2 = q41_dot16(wu[c][0], wu[c][1], a);
            d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
            d2 += __builtin_amdgcn_update_dpp(0, d2, 0xB1, 0xF, 0xF, true);
            a1 += (float) d1 * fdg[c] * sa + fmg[c] * am;
            a2 += (float) d2 * fdu[c] * sa + fmu[c] * am;
        }
        g[t] = qz_wsum_even32_exact(a1);
        u[t] = qz_wsum_even32_exact(a2);
    }
}

// A down-projection weight row group for the 8-lane down mapping (K = FFE / 2 = 256 a
// card): lane li of row `sub` holds values 16 li.. and 128 + 16 li.. of row p0 + sub.
struct q41_w256 { unsigned int a0, a1, b0, b1, dma, dmb; };
__device__ __forceinline__ q41_w256 q41_ld256(const qw & W, int64_t p0, int sub, int li) {
    const int k32 = li >> 1;
    constexpr int RV = FFE / 4, RS = FFE / 2 / 8;   // bytes a row: 128 nibble, 32 (d, m)
    const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr((const char *) W.v) + p0 * RV), (short) 0, 8 * RV, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr((const char *) W.s) + p0 * RS), (short) 0, 8 * RS, 0x00027000);
    const unsigned int voff = (unsigned int) (sub * RV + li * 8), soff = (unsigned int) (sub * RS + k32 * 4);
    q41_w256 w;
    w.a0 = __builtin_amdgcn_raw_buffer_load_b32(rv, voff, 0, 3);
    w.a1 = __builtin_amdgcn_raw_buffer_load_b32(rv, voff + 4u, 0, 3);
    w.b0 = __builtin_amdgcn_raw_buffer_load_b32(rv, voff + 64u, 0, 3);
    w.b1 = __builtin_amdgcn_raw_buffer_load_b32(rv, voff + 68u, 0, 3);
    w.dma = __builtin_amdgcn_raw_buffer_load_b32(rs, soff, 0, 3);
    w.dmb = __builtin_amdgcn_raw_buffer_load_b32(rs, soff + 16u, 0, 3);
    return w;
}
// the row's dot with one 256-value activation slot (codes aq, scales as, block sums asm_
// at that slot), summed over the 8 lanes: every lane of the group gets it
__device__ __forceinline__ float q41_dot256(const q41_w256 & w, const int8_t * aq, const float * as, const float * asm_, int li) {
    const int k32 = li >> 1;
    const uint4 x0 = *(const uint4 *) (aq + li * 16);
    const uint4 x1 = *(const uint4 *) (aq + 128 + li * 16);
    int dta = q41_dot16(w.a0, w.a1, x0);
    int dtb = q41_dot16(w.b0, w.b1, x1);
    dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
    dtb += __builtin_amdgcn_update_dpp(0, dtb, 0xB1, 0xF, 0xF, true);
    float da, ma, db, mb;
    q41_dm(w.dma, da, ma); q41_dm(w.dmb, db, mb);
    float v = (li & 1) == 0 ? ((float) dta * da * as[k32] + ma * asm_[k32]
                             + (float) dtb * db * as[4 + k32] + mb * asm_[4 + k32]) : 0.f;
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __shfl_xor(v, 4, 8);
    return v;
}

// the block-sum part of the down activation quantization: x0..x3 the thread's 4 codes of
// a group of 8 threads (one block of 32), as the Q8 quantizers lay them out; the group's
// code sum times its scale d, valid in every lane of the group
__device__ __forceinline__ float q41_act_bsum(int c0, int c1, int c2, int c3, float d) {
    int s = c0 + c1 + c2 + c3;
    s += __builtin_amdgcn_update_dpp(0, s, 0xB1, 0xF, 0xF, true);
    s += __builtin_amdgcn_update_dpp(0, s, 0x4E, 0xF, 0xF, true);
    s += __shfl_xor(s, 4, 8);
    return (float) s * d;
}

#endif