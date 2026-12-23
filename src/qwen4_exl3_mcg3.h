#ifndef QWEN4_EXL3_MCG3_H
#define QWEN4_EXL3_MCG3_H

/*
 * EXL3-MCG3 (3.00 bpw trellis) exact decoder + NEON batched MoE kernel (Phase 3 Profile A-3b).
 *
 * Matches turboderp-org/exllamav3 (master) exactly:
 *   - exl3_dq.cuh::dq8<3, 1, 4>
 *   - codebook.cuh::decode_3inst<1> (twin IEEE-754 FP16 sum, MCG multiplier 0xCBAC1FED)
 *   - reconstruct.cu::reconstruct_tile
 *   - exl3.py::LinearEXL3.get_weight_tensor():
 *       W = diag(suh) @ H_128 @ W_inner @ H_128 @ diag(svh)
 *     => y = x @ W = FWHT128((FWHT128(x * suh)) @ W_inner) * svh
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define Q4_EXL3_MAGIC         "Q4EXL301"
#define Q4_EXL3_MCG_MULT      0xCBAC1FEDu
#define Q4_EXL3_MCG_XOR_MASK  0x3B603B60u
#define Q4_EXL3_MCG_BIT_MASK  0x8FFF8FFFu
#define Q4_EXL3_HAD_N         128
#define Q4_EXL3_HDR_BYTES     4096u
#define Q4_EXL3_PROJ_BYTES    398336u  /* 393,216 trellis + 4,096 + 1,024 fp16 suh/svh */
#define Q4_EXL3_SLAB_BYTES    1196032u /* 292 * 4096 B (exact O_DIRECT aligned) */

static inline float q4_exl3_fp16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 f16;
    memcpy(&f16, &h, 2);
    return (float)f16;
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) {
            f32 = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f32 = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &f32, 4);
    return f;
#endif
}

/* Exact twin-FP16 MCG decode matching exllamav3 codebook.cuh::decode_3inst<1> */
static inline float q4_exl3_mcg_decode_f32(uint16_t state) {
    uint32_t h = (uint32_t)state * Q4_EXL3_MCG_MULT;
    h = (h & Q4_EXL3_MCG_BIT_MASK) ^ Q4_EXL3_MCG_XOR_MASK;
    return q4_exl3_fp16_to_f32((uint16_t)(h & 0xFFFFu)) +
           q4_exl3_fp16_to_f32((uint16_t)((h >> 16) & 0xFFFFu));
}

#if !(defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC))
/* L2-hot 256 KiB FP32 MCG codebook LUT (initialized once on first use) */
static float g_exl3_mcg_lut[65536];
static int   g_exl3_lut_ready = 0;

static inline void q4_exl3_init_lut(void) {
    if (g_exl3_lut_ready) return;
    for (uint32_t s = 0; s < 65536u; s++) {
        g_exl3_mcg_lut[s] = q4_exl3_mcg_decode_f32((uint16_t)s);
    }
    g_exl3_lut_ready = 1;
}
#else
static inline void q4_exl3_init_lut(void) {}
#endif

/* In-place normalized 128-point Sylvester Fast Walsh-Hadamard Transform (self-inverse). */
static inline void q4_exl3_fwht128_f32(float x[Q4_EXL3_HAD_N]) {
#if defined(__aarch64__)
    for (int i = 0; i < 128; i += 4) {
        float a0 = x[i + 0], b0 = x[i + 1];
        float a1 = x[i + 2], b1 = x[i + 3];
        float c0 = a0 + b0, c1 = a0 - b0;
        float c2 = a1 + b1, c3 = a1 - b1;
        x[i + 0] = c0 + c2;
        x[i + 1] = c1 + c3;
        x[i + 2] = c0 - c2;
        x[i + 3] = c1 - c3;
    }
    for (int len = 4; len < Q4_EXL3_HAD_N; len <<= 1) {
        for (int i = 0; i < Q4_EXL3_HAD_N; i += (len << 1)) {
            for (int j = 0; j < len; j += 4) {
                float32x4_t a = vld1q_f32(x + i + j);
                float32x4_t b = vld1q_f32(x + i + j + len);
                vst1q_f32(x + i + j,       vaddq_f32(a, b));
                vst1q_f32(x + i + j + len, vsubq_f32(a, b));
            }
        }
    }
    const float32x4_t vnorm = vdupq_n_f32(0.08838834764831845f); /* 1 / sqrt(128) */
    for (int i = 0; i < 128; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vnorm));
    }
#else
    for (int len = 1; len < Q4_EXL3_HAD_N; len <<= 1) {
        for (int i = 0; i < Q4_EXL3_HAD_N; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                float a = x[i + j];
                float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float norm = 0.08838834764831845f;
    for (int i = 0; i < Q4_EXL3_HAD_N; i++) x[i] *= norm;
#endif
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
/* Pure-NEON zero-LUT MCG3 twin-FP16 decoder: decodes 8 packed 16-bit trellis states
 * from m into one float16x8_t {w0..w7} using 0 memory loads. */
static inline __attribute__((always_inline)) float16x8_t q4_exl3_decode8_f16(
    uint64_t m,
    int32x4_t vsh,
    uint32x4_t vmask16,
    uint32x4_t v_mult,
    uint32x4_t v_bmask,
    uint32x4_t v_xmask
) {
    uint32x4_t vs0 = vandq_u32(vshlq_u32(vdupq_n_u32((uint32_t)(m >> 12)), vsh), vmask16);
    uint32x4_t vs1 = vandq_u32(vshlq_u32(vdupq_n_u32((uint32_t)m),         vsh), vmask16);
    uint32x4_t h0  = veorq_u32(vandq_u32(vmulq_u32(vs0, v_mult), v_bmask), v_xmask);
    uint32x4_t h1  = veorq_u32(vandq_u32(vmulq_u32(vs1, v_mult), v_bmask), v_xmask);
    float16x8_t lo8 = vreinterpretq_f16_u16(vuzp1q_u16(vreinterpretq_u16_u32(h0), vreinterpretq_u16_u32(h1)));
    float16x8_t hi8 = vreinterpretq_f16_u16(vuzp2q_u16(vreinterpretq_u16_u32(h0), vreinterpretq_u16_u32(h1)));
    return vaddq_f16(lo8, hi8);
}

/* Zero-LUT, zero-tile-buffer NEON FP16 16x16 trellis tile MAC specialized for compile-time B. */
static inline __attribute__((always_inline)) void q4_exl3_tile_mac_neon_B(
    const uint32_t    *p,
    const float16x8_t  vx8[4][6],
    float             *yh_tile,
    int                N,
    const int          B
) {
    static const int32_t sh_vals[4] = { -9, -6, -3, 0 };
    const int32x4_t  vsh     = vld1q_s32(sh_vals);
    const uint32x4_t vmask16 = vdupq_n_u32(0xFFFFu);
    const uint32x4_t v_mult  = vdupq_n_u32(Q4_EXL3_MCG_MULT);
    const uint32x4_t v_bmask = vdupq_n_u32(Q4_EXL3_MCG_BIT_MASK);
    const uint32x4_t v_xmask = vdupq_n_u32(Q4_EXL3_MCG_XOR_MASK);

    uint32_t w_prev = p[23];
    for (int g = 0; g < 8; g++) {
        uint32_t w0  = p[3 * g + 0];
        uint32_t w1  = p[3 * g + 1];
        uint32_t w2  = p[3 * g + 2];
        uint64_t m0  = (((uint64_t)w_prev << 32) | (uint64_t)w0) >> 8;
        uint64_t m1  = (((uint64_t)w0     << 32) | (uint64_t)w1) >> 16;
        uint64_t m12 =  ((uint64_t)w1     << 32) | (uint64_t)w2;
        uint64_t m2  = m12 >> 24;
        uint64_t m3  = m12;
        w_prev = w2;

        float16x8_t wt0 = q4_exl3_decode8_f16(m0, vsh, vmask16, v_mult, v_bmask, v_xmask);
        float16x8_t wt1 = q4_exl3_decode8_f16(m1, vsh, vmask16, v_mult, v_bmask, v_xmask);
        float16x8_t wt2 = q4_exl3_decode8_f16(m2, vsh, vmask16, v_mult, v_bmask, v_xmask);
        float16x8_t wt3 = q4_exl3_decode8_f16(m3, vsh, vmask16, v_mult, v_bmask, v_xmask);

        for (int b = 0; b < B; b++) {
            float16x8_t acc = vmulq_f16(wt0, vx8[0][b]);
            acc = vfmaq_f16(acc, wt1, vx8[1][b]);
            acc = vfmaq_f16(acc, wt2, vx8[2][b]);
            acc = vfmaq_f16(acc, wt3, vx8[3][b]);
            float *yb = yh_tile + (size_t)b * (size_t)N;
            yb[g + 0] += vaddvq_f32(vcvt_f32_f16(vget_low_f16(acc)));
            yb[g + 8] += vaddvq_f32(vcvt_high_f32_f16(acc));
        }
    }
}

/* Compute y[B][N] = x[B][K] @ W_exl3[K][N] for B <= 6 (zero-LUT pure-NEON FP16 path). */
static inline void q4_exl3_proj_batch_cpu(
    const uint8_t *proj_blob,
    int            K,
    int            N,
    const float   *x_all,
    int            B,
    float         *y_all
) {
    const int tk = K / 16;
    const int tn = N / 16;
    const size_t t_bytes = (size_t)tk * (size_t)tn * 96u;
    const uint32_t *trellis = (const uint32_t *)proj_blob;
    const uint16_t *suh_h = (const uint16_t *)(proj_blob + t_bytes);
    const uint16_t *svh_h = (const uint16_t *)(proj_blob + t_bytes + (size_t)K * 2u);

    float xh[6 * 2048];
    for (int b = 0; b < B; b++) {
        const float *xb = x_all + (size_t)b * (size_t)K;
        float       *hb = xh + (size_t)b * (size_t)K;
        for (int k = 0; k < K; k += 4) {
            float32x4_t vs = vcvt_f32_f16(vld1_f16((const float16_t *)(suh_h + k)));
            vst1q_f32(hb + k, vmulq_f32(vld1q_f32(xb + k), vs));
        }
        for (int k = 0; k < K; k += 128) q4_exl3_fwht128_f32(hb + k);
    }

    memset(y_all, 0, (size_t)B * (size_t)N * sizeof(float));
    for (int ik = 0; ik < tk; ik++) {
        float16x8_t vx8[4][6];
        for (int b = 0; b < B; b++) {
            const float *xb = xh + (size_t)b * (size_t)K + (size_t)ik * 16u;
            float32x4_t x01 = vld1q_f32(xb + 0);
            float32x4_t x45 = vld1q_f32(xb + 4);
            float32x4_t x89 = vld1q_f32(xb + 8);
            float32x4_t xcd = vld1q_f32(xb + 12);
            float16x4_t h0 = vcvt_f16_f32(vcombine_f32(vget_low_f32(x01),  vget_low_f32(x89)));
            float16x4_t h1 = vcvt_f16_f32(vcombine_f32(vget_high_f32(x01), vget_high_f32(x89)));
            float16x4_t h2 = vcvt_f16_f32(vcombine_f32(vget_low_f32(x45),  vget_low_f32(xcd)));
            float16x4_t h3 = vcvt_f16_f32(vcombine_f32(vget_high_f32(x45), vget_high_f32(xcd)));
            vx8[0][b] = vcombine_f16(h0, h0);
            vx8[1][b] = vcombine_f16(h1, h1);
            vx8[2][b] = vcombine_f16(h2, h2);
            vx8[3][b] = vcombine_f16(h3, h3);
        }

        const uint32_t *row_t = trellis + (size_t)ik * (size_t)tn * 24u;
        switch (B) {
            case 1: for (int in = 0; in < tn; in++) q4_exl3_tile_mac_neon_B(row_t + (size_t)in * 24u, vx8, y_all + (size_t)in * 16u, N, 1); break;
            case 2: for (int in = 0; in < tn; in++) q4_exl3_tile_mac_neon_B(row_t + (size_t)in * 24u, vx8, y_all + (size_t)in * 16u, N, 2); break;
            case 3: for (int in = 0; in < tn; in++) q4_exl3_tile_mac_neon_B(row_t + (size_t)in * 24u, vx8, y_all + (size_t)in * 16u, N, 3); break;
            case 4: for (int in = 0; in < tn; in++) q4_exl3_tile_mac_neon_B(row_t + (size_t)in * 24u, vx8, y_all + (size_t)in * 16u, N, 4); break;
            case 5: for (int in = 0; in < tn; in++) q4_exl3_tile_mac_neon_B(row_t + (size_t)in * 24u, vx8, y_all + (size_t)in * 16u, N, 5); break;
            default: for (int in = 0; in < tn; in++) q4_exl3_tile_mac_neon_B(row_t + (size_t)in * 24u, vx8, y_all + (size_t)in * 16u, N, 6); break;
        }
    }

    for (int b = 0; b < B; b++) {
        float *yb = y_all + (size_t)b * (size_t)N;
        for (int n = 0; n < N; n += 128) q4_exl3_fwht128_f32(yb + n);
        for (int n = 0; n < N; n += 4) {
            float32x4_t vs = vcvt_f32_f16(vld1_f16((const float16_t *)(svh_h + n)));
            vst1q_f32(yb + n, vmulq_f32(vld1q_f32(yb + n), vs));
        }
    }
}
#else
/* Exact 16x16 trellis tile decode matching dq8<3,1,4> + reconstruct_tile.
 * packed_u32 holds 24 uint32_t (48 uint16_t = 96 bytes). */
static inline void q4_exl3_tile_mac_batch(
    const uint32_t *packed_u32,
    const float    *xh_tile, /* [B][K] pointing at k_base */
    int             K,
    int             B,
    float          *yh_tile, /* [B][N] pointing at n_base */
    int             N
) {
    float tile[16][16];
    for (int lane = 0; lane < 32; lane++) {
        int b1 = ((lane << 3) + 257) * 3;
        int b0 = b1 - 16;
        int b2 = b1 + 21;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        if (i0 >= 24) i0 -= 24;
        if (i2 >= 24) i2 -= 24;
        int s2 = (-b2) & 31;
        uint64_t merged = ((uint64_t)packed_u32[i0] << 32) | (uint64_t)packed_u32[i2];
        int base_r = (lane & 3) << 1;
        int col = ((lane >> 3) << 1) + ((lane & 4) ? 1 : 0);

        tile[base_r + 0][col + 0] = g_exl3_mcg_lut[(uint16_t)(merged >> (s2 + 21))];
        tile[base_r + 1][col + 0] = g_exl3_mcg_lut[(uint16_t)(merged >> (s2 + 18))];
        tile[base_r + 8][col + 0] = g_exl3_mcg_lut[(uint16_t)(merged >> (s2 + 15))];
        tile[base_r + 9][col + 0] = g_exl3_mcg_lut[(uint16_t)(merged >> (s2 + 12))];
        tile[base_r + 0][col + 8] = g_exl3_mcg_lut[(uint16_t)(merged >> (s2 + 9))];
        tile[base_r + 1][col + 8] = g_exl3_mcg_lut[(uint16_t)(merged >> (s2 + 6))];
        tile[base_r + 8][col + 8] = g_exl3_mcg_lut[(uint16_t)(merged >> (s2 + 3))];
        tile[base_r + 9][col + 8] = g_exl3_mcg_lut[(uint16_t)(merged >> s2)];
    }

    for (int b = 0; b < B; b++) {
        const float *xb = xh_tile + (size_t)b * (size_t)K;
        float       *yb = yh_tile + (size_t)b * (size_t)N;
#if defined(__aarch64__)
        float32x4_t a0 = vld1q_f32(yb + 0);
        float32x4_t a1 = vld1q_f32(yb + 4);
        float32x4_t a2 = vld1q_f32(yb + 8);
        float32x4_t a3 = vld1q_f32(yb + 12);
        for (int r = 0; r < 16; r++) {
            float32x4_t vx = vdupq_n_f32(xb[r]);
            a0 = vfmaq_f32(a0, vx, vld1q_f32(tile[r] + 0));
            a1 = vfmaq_f32(a1, vx, vld1q_f32(tile[r] + 4));
            a2 = vfmaq_f32(a2, vx, vld1q_f32(tile[r] + 8));
            a3 = vfmaq_f32(a3, vx, vld1q_f32(tile[r] + 12));
        }
        vst1q_f32(yb + 0,  a0);
        vst1q_f32(yb + 4,  a1);
        vst1q_f32(yb + 8,  a2);
        vst1q_f32(yb + 12, a3);
#else
        for (int r = 0; r < 16; r++) {
            float xv = xb[r];
            for (int c = 0; c < 16; c++) yb[c] += xv * tile[r][c];
        }
#endif
    }
}

/* Compute y[B][N] = x[B][K] @ W_exl3[K][N] for B <= 6 (exact ExLlamaV3 math). */
static inline void q4_exl3_proj_batch_cpu(
    const uint8_t *proj_blob,
    int            K,
    int            N,
    const float   *x_all,
    int            B,
    float         *y_all
) {
    q4_exl3_init_lut();
    const int tk = K / 16;
    const int tn = N / 16;
    const size_t t_bytes = (size_t)tk * (size_t)tn * 96u;
    const uint32_t *trellis = (const uint32_t *)proj_blob;
    const uint16_t *suh_h = (const uint16_t *)(proj_blob + t_bytes);
    const uint16_t *svh_h = (const uint16_t *)(proj_blob + t_bytes + (size_t)K * 2u);

    float xh[6 * 2048];
    for (int b = 0; b < B; b++) {
        const float *xb = x_all + (size_t)b * (size_t)K;
        float       *hb = xh + (size_t)b * (size_t)K;
        for (int k = 0; k < K; k++) hb[k] = xb[k] * q4_exl3_fp16_to_f32(suh_h[k]);
        for (int k = 0; k < K; k += 128) q4_exl3_fwht128_f32(hb + k);
    }

    memset(y_all, 0, (size_t)B * (size_t)N * sizeof(float));
    for (int ik = 0; ik < tk; ik++) {
        const uint32_t *row_t = trellis + (size_t)ik * (size_t)tn * 24u;
        const float *xh_t = xh + (size_t)ik * 16u;
        for (int in = 0; in < tn; in++) {
            q4_exl3_tile_mac_batch(row_t + (size_t)in * 24u, xh_t, K, B, y_all + (size_t)in * 16u, N);
        }
    }

    for (int b = 0; b < B; b++) {
        float *yb = y_all + (size_t)b * (size_t)N;
        for (int n = 0; n < N; n += 128) q4_exl3_fwht128_f32(yb + n);
        for (int n = 0; n < N; n++) yb[n] *= q4_exl3_fp16_to_f32(svh_h[n]);
    }
}
#endif

/* Compute one full EXL3-MCG3 expert (gate + up -> SwiGLU -> down) for B <= 6 tokens. */
static inline void q4_exl3_expert_batch_cpu_le6(
    const uint8_t *slab,
    const float   *x_all, /* [B * 2048] */
    int            B,
    float         *y_out  /* [B * 2048] */
) {
    float fg[6 * 512];
    float fu[6 * 512];
    q4_exl3_proj_batch_cpu(slab + 0u * Q4_EXL3_PROJ_BYTES, 2048, 512, x_all, B, fg);
    q4_exl3_proj_batch_cpu(slab + 1u * Q4_EXL3_PROJ_BYTES, 2048, 512, x_all, B, fu);
    for (int i = 0; i < B * 512; i++) {
        fg[i] = (fg[i] / (1.0f + expf(-fg[i]))) * fu[i];
    }
    q4_exl3_proj_batch_cpu(slab + 2u * Q4_EXL3_PROJ_BYTES, 512, 2048, fg, B, y_out);
}

/* Compute one full EXL3-MCG3 expert for arbitrary B (safely chunked in slices of <= 6). */
static inline void q4_exl3_expert_batch_cpu(
    const uint8_t *slab,
    const float   *x_all, /* [B * 2048] */
    int            B,
    float         *y_out  /* [B * 2048] */
) {
    for (int t0 = 0; t0 < B; t0 += 6) {
        int nt = B - t0;
        if (nt > 6) nt = 6;
        q4_exl3_expert_batch_cpu_le6(slab, x_all + (size_t)t0 * 2048u, nt, y_out + (size_t)t0 * 2048u);
    }
}

#endif /* QWEN4_EXL3_MCG3_H */
