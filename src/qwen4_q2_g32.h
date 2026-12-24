#ifndef QWEN4_Q2_G32_H
#define QWEN4_Q2_G32_H

/* Stack 3 (M6): Zero-LUT Linear Planar Q2_g32 Symmetric W2-SEQ format ("Q4Q2G321").
 *
 * Weights sit on symmetric levels {-3, -1, +1, +3} encoded as q in {0, 1, 2, 3}:
 *   w = bf16(s) * (2*q - 3)   (zero bias bytes!)
 *
 * File layout (4096 B header, zero-padded):
 *   [0..7]   magic = "Q4Q2G321"
 *   [8..11]  version = 1
 *   [12..15] n_layers = 40
 *   [16..19] n_experts = 256
 *   [20..23] slab_bytes = 983,040   (240 * 4096 = 60 * 16384, O_DIRECT & 4-part aligned)
 *   [24..27] proj_bytes = 327,680   (80 * 4096, 128 B HVX aligned)
 *   [28..31] group_size = 32
 *
 * Per-projection planar layout (327,680 B, 1,048,576 weights, 32,768 g32 groups):
 *   [0..262143]       w_lo2 (262,144 B): exact same byte layout as Q3_g64 w_lo2
 *   [262144..327679]  s     ( 65,536 B): uint16 BF16 scales [M, K/32]
 *
 * Expert slab (983,040 B = 0.983 MB/exp, ~9.38 GiB total for 40x256):
 *   gate (512x2048) @ 0
 *   up   (512x2048) @ 327,680
 *   down (2048x512) @ 655,360
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define Q4_Q2_MAGIC      "Q4Q2G321"
#define Q4_Q2_HDR_BYTES  4096u
#define Q4_Q2_PROJ_W2    262144u
#define Q4_Q2_PROJ_S     65536u
#define Q4_Q2_PROJ_BYTES 327680u
#define Q4_Q2_SLAB_BYTES 983040u
#define Q4_Q2_MAX_BATCH  6

static inline float q4_q2_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t q4_q2_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

/* Unpack a single weight (r, k) matching Q3_g64 w_lo2 byte layout exactly. */
static inline float q4_q2_unpack_one(const uint8_t *proj, int M, int K, int r, int k) {
    (void)M;
    int c      = k >> 8;
    int in_blk = k & 255;
    int b      = in_blk >> 1;
    int is_odd = in_blk & 1;
    int q_lo;
    if (K == 2048) {
        int j  = c >> 1;
        int cs = c & 1;
        uint8_t byte_lo = proj[(size_t)r * 512u + (size_t)j * 128u + (size_t)b];
        int shift_lo = (cs * 2 + is_odd) * 2;
        q_lo = (byte_lo >> shift_lo) & 3;
    } else {
        uint8_t byte_lo = proj[(size_t)r * 128u + (size_t)b];
        int shift_lo = (c * 2 + is_odd) * 2;
        q_lo = (byte_lo >> shift_lo) & 3;
    }
    int ng = K >> 5;
    int g  = k >> 5;
    const uint16_t *s_ptr = (const uint16_t *)(proj + Q4_Q2_PROJ_W2);
    float sc = q4_q2_bf16_to_f32(s_ptr[(size_t)r * (size_t)ng + (size_t)g]);
    return sc * (float)(2 * q_lo - 3);
}

typedef struct {
    int8_t xev[1024];
    int8_t xod[1024];
    float  sc[64]; /* per-g32 activation scale */
    float  sx[64]; /* sc[g] * sum(x_q[g]) for symmetric -3*s*sx correction */
} q4_q2_xq_t;

static inline void q4_q2_quantize_x(const float *x, int K, q4_q2_xq_t *xq) {
    const int ng = K >> 5; /* 64 for K=2048, 16 for K=512 */
    for (int g = 0; g < ng; g++) {
        const float *xg = x + (size_t)g * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xg[i]);
            if (a > amax) amax = a;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int sum_x = 0;
        int base = g * 16;
        for (int i = 0; i < 16; i++) {
            int qe = (int)lrintf(xg[2 * i] * inv);
            int qo = (int)lrintf(xg[2 * i + 1] * inv);
            if (qe > 127) qe = 127; else if (qe < -127) qe = -127;
            if (qo > 127) qo = 127; else if (qo < -127) qo = -127;
            xq->xev[base + i] = (int8_t)qe;
            xq->xod[base + i] = (int8_t)qo;
            sum_x += qe + qo;
        }
        xq->sc[g] = sc;
        xq->sx[g] = sc * (float)sum_x;
    }
}

static inline void q4_q2_proj_batch_cpu(const uint8_t *proj, int M, int K, const float *x, int B, float *y) {
    if (B > Q4_Q2_MAX_BATCH) {
        for (int b0 = 0; b0 < B; b0 += Q4_Q2_MAX_BATCH) {
            int cb = B - b0;
            if (cb > Q4_Q2_MAX_BATCH) cb = Q4_Q2_MAX_BATCH;
            q4_q2_proj_batch_cpu(proj, M, K, x + (size_t)b0 * (size_t)K, cb, y + (size_t)b0 * (size_t)M);
        }
        return;
    }

    const uint8_t *w_lo2 = proj;
    const uint16_t *s_u16 = (const uint16_t *)(proj + Q4_Q2_PROJ_W2);
    const int ng = K >> 5;

    q4_q2_xq_t xqs[Q4_Q2_MAX_BATCH];
    for (int t = 0; t < B; t++) q4_q2_quantize_x(x + (size_t)t * (size_t)K, K, &xqs[t]);

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    (void)ng;
    const uint8x16_t m03 = vdupq_n_u8(3u);
    if (K == 2048) {
        for (int r = 0; r < M; r++) {
            const uint8_t *wr = w_lo2 + (size_t)r * 512u;
            const uint16_t *sr = s_u16 + (size_t)r * 64u;
            float acc[Q4_Q2_MAX_BATCH];
            for (int t = 0; t < B; t++) acc[t] = 0.0f;

            for (int j = 0; j < 4; j++) {
                const uint8_t *wj = wr + (size_t)j * 128u;
                for (int s = 0; s < 8; s++) {
                    /* 16 bytes = 1 g32 group per 16-weight even/odd lane across 4 packed shifts */
                    uint8x16_t raw = vld1q_u8(wj + (size_t)s * 16u);
                    uint8x16_t we0 = vandq_u8(raw, m03);
                    uint8x16_t wo0 = vandq_u8(vshrq_n_u8(raw, 2), m03);
                    uint8x16_t we1 = vandq_u8(vshrq_n_u8(raw, 4), m03);
                    uint8x16_t wo1 = vshrq_n_u8(raw, 6);

                    int g0 = j * 16 + s;
                    int g1 = j * 16 + 8 + s;
                    float sc0 = q4_q2_bf16_to_f32(sr[g0]);
                    float sc1 = q4_q2_bf16_to_f32(sr[g1]);
                    int o0 = g0 * 16;
                    int o1 = g1 * 16;
                    for (int t = 0; t < B; t++) {
                        int32x4_t d0 = vdupq_n_s32(0);
                        int32x4_t d1 = vdupq_n_s32(0);
                        d0 = vusdotq_s32(d0, we0, vld1q_s8(xqs[t].xev + o0));
                        d0 = vusdotq_s32(d0, wo0, vld1q_s8(xqs[t].xod + o0));
                        d1 = vusdotq_s32(d1, we1, vld1q_s8(xqs[t].xev + o1));
                        d1 = vusdotq_s32(d1, wo1, vld1q_s8(xqs[t].xod + o1));
                        acc[t] += sc0 * (2.0f * (float)vaddvq_s32(d0) * xqs[t].sc[g0] - 3.0f * xqs[t].sx[g0]);
                        acc[t] += sc1 * (2.0f * (float)vaddvq_s32(d1) * xqs[t].sc[g1] - 3.0f * xqs[t].sx[g1]);
                    }
                }
            }
            for (int t = 0; t < B; t++) y[(size_t)t * (size_t)M + (size_t)r] = acc[t];
        }
    } else {
        /* K == 512 (down_proj) */
        for (int r = 0; r < M; r++) {
            const uint8_t *wr = w_lo2 + (size_t)r * 128u;
            const uint16_t *sr = s_u16 + (size_t)r * 16u;
            float acc[Q4_Q2_MAX_BATCH];
            for (int t = 0; t < B; t++) acc[t] = 0.0f;
            for (int s = 0; s < 8; s++) {
                uint8x16_t raw = vld1q_u8(wr + (size_t)s * 16u);
                uint8x16_t we0 = vandq_u8(raw, m03);
                uint8x16_t wo0 = vandq_u8(vshrq_n_u8(raw, 2), m03);
                uint8x16_t we1 = vandq_u8(vshrq_n_u8(raw, 4), m03);
                uint8x16_t wo1 = vshrq_n_u8(raw, 6);
                int g0 = s, g1 = 8 + s;
                float sc0 = q4_q2_bf16_to_f32(sr[g0]);
                float sc1 = q4_q2_bf16_to_f32(sr[g1]);
                int o0 = g0 * 16, o1 = g1 * 16;
                for (int t = 0; t < B; t++) {
                    int32x4_t d0 = vdupq_n_s32(0);
                    int32x4_t d1 = vdupq_n_s32(0);
                    d0 = vusdotq_s32(d0, we0, vld1q_s8(xqs[t].xev + o0));
                    d0 = vusdotq_s32(d0, wo0, vld1q_s8(xqs[t].xod + o0));
                    d1 = vusdotq_s32(d1, we1, vld1q_s8(xqs[t].xev + o1));
                    d1 = vusdotq_s32(d1, wo1, vld1q_s8(xqs[t].xod + o1));
                    acc[t] += sc0 * (2.0f * (float)vaddvq_s32(d0) * xqs[t].sc[g0] - 3.0f * xqs[t].sx[g0]);
                    acc[t] += sc1 * (2.0f * (float)vaddvq_s32(d1) * xqs[t].sc[g1] - 3.0f * xqs[t].sx[g1]);
                }
            }
            for (int t = 0; t < B; t++) y[(size_t)t * (size_t)M + (size_t)r] = acc[t];
        }
    }
#else
    (void)w_lo2;
    (void)s_u16;
    for (int t = 0; t < B; t++) {
        for (int r = 0; r < M; r++) {
            float acc = 0.0f;
            for (int g = 0; g < ng; g++) {
                float sc = q4_q2_bf16_to_f32(s_u16[(size_t)r * (size_t)ng + (size_t)g]);
                int32_t dot = 0;
                int base = g * 16;
                for (int i = 0; i < 16; i++) {
                    int k0 = g * 32 + 2 * i;
                    int k1 = k0 + 1;
                    int c0 = k0 >> 8, in0 = k0 & 255, b0 = in0 >> 1;
                    int c1 = k1 >> 8, in1 = k1 & 255, b1 = in1 >> 1;
                    int q0, q1;
                    if (K == 2048) {
                        uint8_t by0 = w_lo2[(size_t)r * 512u + (size_t)(c0 >> 1) * 128u + (size_t)b0];
                        uint8_t by1 = w_lo2[(size_t)r * 512u + (size_t)(c1 >> 1) * 128u + (size_t)b1];
                        q0 = (by0 >> (((c0 & 1) * 2) * 2)) & 3;
                        q1 = (by1 >> (((c1 & 1) * 2 + 1) * 2)) & 3;
                    } else {
                        uint8_t by0 = w_lo2[(size_t)r * 128u + (size_t)b0];
                        uint8_t by1 = w_lo2[(size_t)r * 128u + (size_t)b1];
                        q0 = (by0 >> ((c0 * 2) * 2)) & 3;
                        q1 = (by1 >> ((c1 * 2 + 1) * 2)) & 3;
                    }
                    dot += q0 * (int32_t)xqs[t].xev[base + i];
                    dot += q1 * (int32_t)xqs[t].xod[base + i];
                }
                acc += sc * (2.0f * (float)dot * xqs[t].sc[g] - 3.0f * xqs[t].sx[g]);
            }
            y[(size_t)t * (size_t)M + (size_t)r] = acc;
        }
    }
#endif
}

static inline void q4_q2_expert_batch_cpu(const uint8_t *slab, const float *x, int B, float *y) {
    if (B > Q4_Q2_MAX_BATCH) {
        for (int b0 = 0; b0 < B; b0 += Q4_Q2_MAX_BATCH) {
            int cb = B - b0;
            if (cb > Q4_Q2_MAX_BATCH) cb = Q4_Q2_MAX_BATCH;
            q4_q2_expert_batch_cpu(slab, x + (size_t)b0 * 2048u, cb, y + (size_t)b0 * 2048u);
        }
        return;
    }
    const uint8_t *p_gate = slab;
    const uint8_t *p_up   = slab + Q4_Q2_PROJ_BYTES;
    const uint8_t *p_down = slab + 2u * Q4_Q2_PROJ_BYTES;

    float gate_out[Q4_Q2_MAX_BATCH * 512];
    float up_out[Q4_Q2_MAX_BATCH * 512];
    q4_q2_proj_batch_cpu(p_gate, 512, 2048, x, B, gate_out);
    q4_q2_proj_batch_cpu(p_up,   512, 2048, x, B, up_out);

    for (int i = 0; i < B * 512; i++) {
        float g = gate_out[i];
        gate_out[i] = (g / (1.0f + expf(-g))) * up_out[i];
    }
    q4_q2_proj_batch_cpu(p_down, 2048, 512, gate_out, B, y);
}

#endif /* QWEN4_Q2_G32_H */
