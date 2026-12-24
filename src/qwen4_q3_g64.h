#ifndef QWEN4_Q3_G64_H
#define QWEN4_Q3_G64_H

/*
 * Linear Planar Q3_g64 MSE format + ARM64 NEON vusdot/sdot batched MoE kernel.
 *
 * File header (4096 B):
 *   [0..7]   magic = "Q4Q3G641"
 *   [8..11]  version = 1
 *   [12..15] n_layers = 40
 *   [16..19] n_experts = 256
 *   [20..23] slab_bytes = 1376256
 *   [24..27] proj_bytes = 458752
 *   [28..31] group_size = 64
 *
 * Per-projection planar layout (458,752 B = 112 * 4096 B, 128B HVX aligned):
 *   w_lo2 : 262,144 B (offset 0)      — 2 low bits, even/odd deinterleaved per 256-weight block
 *   w_hi1 : 131,072 B (offset 262144) — 1 high bit, even/odd deinterleaved per 256-weight block
 *   s     :  32,768 B (offset 393216) — BF16 scale per 64 weights
 *   b     :  32,768 B (offset 425984) — BF16 bias per 64 weights
 *
 * Per-expert slab (1,376,256 B = 336 * 4096 B, O_DIRECT aligned):
 *   gate (512x2048) + up (512x2048) + down (2048x512)
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define Q4_Q3_MAGIC      "Q4Q3G641"
#define Q4_Q3_HDR_BYTES  4096u
#define Q4_Q3_PROJ_W2    262144u
#define Q4_Q3_PROJ_W1    131072u
#define Q4_Q3_PROJ_S     32768u
#define Q4_Q3_PROJ_B     32768u
#define Q4_Q3_PROJ_BYTES 458752u  /* 112 * 4096 */
#define Q4_Q3_SLAB_BYTES 1376256u /* 336 * 4096 */
#define Q4_Q3_MAX_BATCH  6

static inline float q4_q3_bf16_to_f32(uint16_t bf) {
    uint32_t u = (uint32_t)bf << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t q4_q3_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding) >> 16);
}

/* Dequantize one weight q (0..7) at (r, k) from planar Q3 projection */
static inline uint8_t q4_q3_unpack_one(const uint8_t *proj, int M, int K, int r, int k) {
    (void)M;
    const uint8_t *w_lo2 = proj;
    const uint8_t *w_hi1 = proj + Q4_Q3_PROJ_W2;
    const int c = k >> 8;             /* 256-weight block */
    const int in_blk = k & 255;
    const int b = in_blk >> 1;        /* 0..127 */
    const int is_odd = in_blk & 1;    /* 0=even, 1=odd */
    uint8_t lo2, hi1;
    if (K == 2048) {
        const int j = c >> 1;         /* 0..3 */
        const int cs = c & 1;         /* 0..1 */
        const int shift_lo = (cs * 2 + is_odd) * 2;
        lo2 = (uint8_t)((w_lo2[r * 512 + j * 128 + b] >> shift_lo) & 3u);
        const int h = c >> 2;         /* 0..1 */
        const int ch = c & 3;         /* 0..3 */
        const int shift_hi = ch * 2 + is_odd;
        hi1 = (uint8_t)(((w_hi1[r * 256 + h * 128 + b] >> shift_hi) & 1u) << 2);
    } else {
        /* K == 512 */
        const int shift_lo = (c * 2 + is_odd) * 2;
        lo2 = (uint8_t)((w_lo2[r * 128 + b] >> shift_lo) & 3u);
        const int p = r >> 1;
        const int rp = r & 1;
        const int shift_hi = rp * 4 + c * 2 + is_odd;
        hi1 = (uint8_t)(((w_hi1[p * 128 + b] >> shift_hi) & 1u) << 2);
    }
    return (uint8_t)(lo2 | hi1);
}

/* Deinterleaved per-group (64 weights) int8 activation quantization */
typedef struct {
    int8_t xev[1024]; /* up to K=2048 -> 1024 even weights */
    int8_t xod[1024]; /* up to K=2048 -> 1024 odd weights  */
    float  sc[32];    /* per-group scale: max_abs / 127.0f */
    float  sx[32];    /* per-group scale * sum(x_q)        */
} q4_q3_xq_t;

static inline void q4_q3_quantize_x(const float *x, int K, q4_q3_xq_t *xq) {
    const int ng = K >> 6;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + g * 64;
        float amax = 0.0f;
#if defined(__aarch64__)
        float32x4_t vm = vdupq_n_f32(0.0f);
        for (int i = 0; i < 64; i += 4) {
            vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(xg + i)));
        }
        amax = vmaxvq_f32(vm);
#else
        for (int i = 0; i < 64; i++) {
            float a = fabsf(xg[i]);
            if (a > amax) amax = a;
        }
#endif
        const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int8_t *ev = xq->xev + g * 32;
        int8_t *od = xq->xod + g * 32;
        int32_t sum = 0;
        for (int b = 0; b < 32; b++) {
            int qe = (int)lrintf(xg[2 * b + 0] * isc);
            int qo = (int)lrintf(xg[2 * b + 1] * isc);
            if (qe > 127) qe = 127; else if (qe < -127) qe = -127;
            if (qo > 127) qo = 127; else if (qo < -127) qo = -127;
            ev[b] = (int8_t)qe;
            od[b] = (int8_t)qo;
            sum += qe + qo;
        }
        xq->sc[g] = sc;
        xq->sx[g] = sc * (float)sum;
    }
}

/*
 * Batched Q3_g64 projection: y[B][M] = x[B][K] @ W^T
 * Supported: (M=512, K=2048) for gate/up, (M=2048, K=512) for down.
 * Automatically chunks B > 6 to stay within fixed stack scratch.
 */
static inline void q4_q3_proj_batch_cpu(
    const uint8_t *proj, int M, int K,
    const float *x, int B, float *y)
{
    if (B <= 0) return;
    while (B > Q4_Q3_MAX_BATCH) {
        q4_q3_proj_batch_cpu(proj, M, K, x, Q4_Q3_MAX_BATCH, y);
        x += (size_t)Q4_Q3_MAX_BATCH * (size_t)K;
        y += (size_t)Q4_Q3_MAX_BATCH * (size_t)M;
        B -= Q4_Q3_MAX_BATCH;
    }

    const uint8_t *w_lo2 = proj;
    const uint8_t *w_hi1 = proj + Q4_Q3_PROJ_W2;
    const uint16_t *s_bf = (const uint16_t *)(proj + Q4_Q3_PROJ_W2 + Q4_Q3_PROJ_W1);
    const uint16_t *b_bf = (const uint16_t *)(proj + Q4_Q3_PROJ_W2 + Q4_Q3_PROJ_W1 + Q4_Q3_PROJ_S);
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    q4_q3_xq_t xqs[Q4_Q3_MAX_BATCH];
    for (int t = 0; t < B; t++) {
        q4_q3_quantize_x(x + (size_t)t * (size_t)K, K, &xqs[t]);
    }
    const uint8x16_t m03 = vdupq_n_u8(0x03u);
    const uint8x16_t m04 = vdupq_n_u8(0x04u);

    if (K == 2048) {
        /* gate / up: M=512, K=2048, 32 groups (8 blocks of 256) */
        for (int r = 0; r < M; r++) {
            const uint8_t  *rl2 = w_lo2 + (size_t)r * 512u;
            const uint8_t  *rh1 = w_hi1 + (size_t)r * 256u;
            const uint16_t *sr  = s_bf  + (size_t)r * 32u;
            const uint16_t *br  = b_bf  + (size_t)r * 32u;
            float acc[Q4_Q3_MAX_BATCH] = {0};

            for (int h = 0; h < 2; h++) {
                const uint8_t *hl0 = rl2 + (h * 2 + 0) * 128;
                const uint8_t *hl1 = rl2 + (h * 2 + 1) * 128;
                const uint8_t *hh  = rh1 + h * 128;
                for (int s = 0; s < 4; s++) {
                    const int b_off = s * 32;
                    /* Load 32 bytes each from hl0, hl1, hh => 4 groups of 64 weights */
                    uint8x16_t vl0a = vld1q_u8(hl0 + b_off),      vl0b = vld1q_u8(hl0 + b_off + 16);
                    uint8x16_t vl1a = vld1q_u8(hl1 + b_off),      vl1b = vld1q_u8(hl1 + b_off + 16);
                    uint8x16_t vha  = vld1q_u8(hh  + b_off),      vhb  = vld1q_u8(hh  + b_off + 16);

                    /* Group g0 = 16*h + s (c = 4*h + 0) */
                    const int g0 = 16 * h + 0 * 4 + s;
                    uint8x16_t e0a = vorrq_u8(vandq_u8(vl0a, m03), vandq_u8(vshlq_n_u8(vha, 2), m04));
                    uint8x16_t e0b = vorrq_u8(vandq_u8(vl0b, m03), vandq_u8(vshlq_n_u8(vhb, 2), m04));
                    uint8x16_t o0a = vorrq_u8(vandq_u8(vshrq_n_u8(vl0a, 2), m03), vandq_u8(vshlq_n_u8(vha, 1), m04));
                    uint8x16_t o0b = vorrq_u8(vandq_u8(vshrq_n_u8(vl0b, 2), m03), vandq_u8(vshlq_n_u8(vhb, 1), m04));

                    /* Group g1 = 16*h + 4 + s (c = 4*h + 1) */
                    const int g1 = 16 * h + 1 * 4 + s;
                    uint8x16_t e1a = vorrq_u8(vandq_u8(vshrq_n_u8(vl0a, 4), m03), vandq_u8(vha, m04));
                    uint8x16_t e1b = vorrq_u8(vandq_u8(vshrq_n_u8(vl0b, 4), m03), vandq_u8(vhb, m04));
                    uint8x16_t o1a = vorrq_u8(vandq_u8(vshrq_n_u8(vl0a, 6), m03), vandq_u8(vshrq_n_u8(vha, 1), m04));
                    uint8x16_t o1b = vorrq_u8(vandq_u8(vshrq_n_u8(vl0b, 6), m03), vandq_u8(vshrq_n_u8(vhb, 1), m04));

                    /* Group g2 = 16*h + 8 + s (c = 4*h + 2) */
                    const int g2 = 16 * h + 2 * 4 + s;
                    uint8x16_t e2a = vorrq_u8(vandq_u8(vl1a, m03), vandq_u8(vshrq_n_u8(vha, 2), m04));
                    uint8x16_t e2b = vorrq_u8(vandq_u8(vl1b, m03), vandq_u8(vshrq_n_u8(vhb, 2), m04));
                    uint8x16_t o2a = vorrq_u8(vandq_u8(vshrq_n_u8(vl1a, 2), m03), vandq_u8(vshrq_n_u8(vha, 3), m04));
                    uint8x16_t o2b = vorrq_u8(vandq_u8(vshrq_n_u8(vl1b, 2), m03), vandq_u8(vshrq_n_u8(vhb, 3), m04));

                    /* Group g3 = 16*h + 12 + s (c = 4*h + 3) */
                    const int g3 = 16 * h + 3 * 4 + s;
                    uint8x16_t e3a = vorrq_u8(vandq_u8(vshrq_n_u8(vl1a, 4), m03), vandq_u8(vshrq_n_u8(vha, 4), m04));
                    uint8x16_t e3b = vorrq_u8(vandq_u8(vshrq_n_u8(vl1b, 4), m03), vandq_u8(vshrq_n_u8(vhb, 4), m04));
                    uint8x16_t o3a = vorrq_u8(vandq_u8(vshrq_n_u8(vl1a, 6), m03), vandq_u8(vshrq_n_u8(vha, 5), m04));
                    uint8x16_t o3b = vorrq_u8(vandq_u8(vshrq_n_u8(vl1b, 6), m03), vandq_u8(vshrq_n_u8(vhb, 5), m04));

                    const float ws0 = q4_q3_bf16_to_f32(sr[g0]), wb0 = q4_q3_bf16_to_f32(br[g0]);
                    const float ws1 = q4_q3_bf16_to_f32(sr[g1]), wb1 = q4_q3_bf16_to_f32(br[g1]);
                    const float ws2 = q4_q3_bf16_to_f32(sr[g2]), wb2 = q4_q3_bf16_to_f32(br[g2]);
                    const float ws3 = q4_q3_bf16_to_f32(sr[g3]), wb3 = q4_q3_bf16_to_f32(br[g3]);

                    for (int t = 0; t < B; t++) {
                        int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0), d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
                        d0 = vusdotq_s32(d0, e0a, vld1q_s8(xqs[t].xev + g0 * 32));
                        d0 = vusdotq_s32(d0, e0b, vld1q_s8(xqs[t].xev + g0 * 32 + 16));
                        d0 = vusdotq_s32(d0, o0a, vld1q_s8(xqs[t].xod + g0 * 32));
                        d0 = vusdotq_s32(d0, o0b, vld1q_s8(xqs[t].xod + g0 * 32 + 16));

                        d1 = vusdotq_s32(d1, e1a, vld1q_s8(xqs[t].xev + g1 * 32));
                        d1 = vusdotq_s32(d1, e1b, vld1q_s8(xqs[t].xev + g1 * 32 + 16));
                        d1 = vusdotq_s32(d1, o1a, vld1q_s8(xqs[t].xod + g1 * 32));
                        d1 = vusdotq_s32(d1, o1b, vld1q_s8(xqs[t].xod + g1 * 32 + 16));

                        d2 = vusdotq_s32(d2, e2a, vld1q_s8(xqs[t].xev + g2 * 32));
                        d2 = vusdotq_s32(d2, e2b, vld1q_s8(xqs[t].xev + g2 * 32 + 16));
                        d2 = vusdotq_s32(d2, o2a, vld1q_s8(xqs[t].xod + g2 * 32));
                        d2 = vusdotq_s32(d2, o2b, vld1q_s8(xqs[t].xod + g2 * 32 + 16));

                        d3 = vusdotq_s32(d3, e3a, vld1q_s8(xqs[t].xev + g3 * 32));
                        d3 = vusdotq_s32(d3, e3b, vld1q_s8(xqs[t].xev + g3 * 32 + 16));
                        d3 = vusdotq_s32(d3, o3a, vld1q_s8(xqs[t].xod + g3 * 32));
                        d3 = vusdotq_s32(d3, o3b, vld1q_s8(xqs[t].xod + g3 * 32 + 16));

                        acc[t] += ws0 * xqs[t].sc[g0] * (float)vaddvq_s32(d0) + wb0 * xqs[t].sx[g0];
                        acc[t] += ws1 * xqs[t].sc[g1] * (float)vaddvq_s32(d1) + wb1 * xqs[t].sx[g1];
                        acc[t] += ws2 * xqs[t].sc[g2] * (float)vaddvq_s32(d2) + wb2 * xqs[t].sx[g2];
                        acc[t] += ws3 * xqs[t].sc[g3] * (float)vaddvq_s32(d3) + wb3 * xqs[t].sx[g3];
                    }
                }
            }
            for (int t = 0; t < B; t++) y[(size_t)t * (size_t)M + (size_t)r] = acc[t];
        }
        return;
    } else {
        /* down: M=2048, K=512, 8 groups (2 blocks of 256), row pairs share w_hi1 */
        const int npairs = M >> 1;
        for (int p = 0; p < npairs; p++) {
            const int r0 = p * 2, r1 = p * 2 + 1;
            const uint8_t  *rl0 = w_lo2 + (size_t)r0 * 128u;
            const uint8_t  *rl1 = w_lo2 + (size_t)r1 * 128u;
            const uint8_t  *hh  = w_hi1 + (size_t)p  * 128u;
            const uint16_t *sr0 = s_bf  + (size_t)r0 * 8u;
            const uint16_t *br0 = b_bf  + (size_t)r0 * 8u;
            const uint16_t *sr1 = s_bf  + (size_t)r1 * 8u;
            const uint16_t *br1 = b_bf  + (size_t)r1 * 8u;
            float acc0[Q4_Q3_MAX_BATCH] = {0}, acc1[Q4_Q3_MAX_BATCH] = {0};

            for (int s = 0; s < 4; s++) {
                const int b_off = s * 32;
                const int g0 = s, g1 = 4 + s;
                uint8x16_t l0a = vld1q_u8(rl0 + b_off), l0b = vld1q_u8(rl0 + b_off + 16);
                uint8x16_t l1a = vld1q_u8(rl1 + b_off), l1b = vld1q_u8(rl1 + b_off + 16);
                uint8x16_t ha  = vld1q_u8(hh  + b_off), hb  = vld1q_u8(hh  + b_off + 16);

                /* row 2p */
                uint8x16_t r0e0a = vorrq_u8(vandq_u8(l0a, m03), vandq_u8(vshlq_n_u8(ha, 2), m04));
                uint8x16_t r0e0b = vorrq_u8(vandq_u8(l0b, m03), vandq_u8(vshlq_n_u8(hb, 2), m04));
                uint8x16_t r0o0a = vorrq_u8(vandq_u8(vshrq_n_u8(l0a, 2), m03), vandq_u8(vshlq_n_u8(ha, 1), m04));
                uint8x16_t r0o0b = vorrq_u8(vandq_u8(vshrq_n_u8(l0b, 2), m03), vandq_u8(vshlq_n_u8(hb, 1), m04));
                uint8x16_t r0e1a = vorrq_u8(vandq_u8(vshrq_n_u8(l0a, 4), m03), vandq_u8(ha, m04));
                uint8x16_t r0e1b = vorrq_u8(vandq_u8(vshrq_n_u8(l0b, 4), m03), vandq_u8(hb, m04));
                uint8x16_t r0o1a = vorrq_u8(vandq_u8(vshrq_n_u8(l0a, 6), m03), vandq_u8(vshrq_n_u8(ha, 1), m04));
                uint8x16_t r0o1b = vorrq_u8(vandq_u8(vshrq_n_u8(l0b, 6), m03), vandq_u8(vshrq_n_u8(hb, 1), m04));

                /* row 2p+1 */
                uint8x16_t r1e0a = vorrq_u8(vandq_u8(l1a, m03), vandq_u8(vshrq_n_u8(ha, 2), m04));
                uint8x16_t r1e0b = vorrq_u8(vandq_u8(l1b, m03), vandq_u8(vshrq_n_u8(hb, 2), m04));
                uint8x16_t r1o0a = vorrq_u8(vandq_u8(vshrq_n_u8(l1a, 2), m03), vandq_u8(vshrq_n_u8(ha, 3), m04));
                uint8x16_t r1o0b = vorrq_u8(vandq_u8(vshrq_n_u8(l1b, 2), m03), vandq_u8(vshrq_n_u8(hb, 3), m04));
                uint8x16_t r1e1a = vorrq_u8(vandq_u8(vshrq_n_u8(l1a, 4), m03), vandq_u8(vshrq_n_u8(ha, 4), m04));
                uint8x16_t r1e1b = vorrq_u8(vandq_u8(vshrq_n_u8(l1b, 4), m03), vandq_u8(vshrq_n_u8(hb, 4), m04));
                uint8x16_t r1o1a = vorrq_u8(vandq_u8(vshrq_n_u8(l1a, 6), m03), vandq_u8(vshrq_n_u8(ha, 5), m04));
                uint8x16_t r1o1b = vorrq_u8(vandq_u8(vshrq_n_u8(l1b, 6), m03), vandq_u8(vshrq_n_u8(hb, 5), m04));

                const float s00 = q4_q3_bf16_to_f32(sr0[g0]), b00 = q4_q3_bf16_to_f32(br0[g0]);
                const float s01 = q4_q3_bf16_to_f32(sr0[g1]), b01 = q4_q3_bf16_to_f32(br0[g1]);
                const float s10 = q4_q3_bf16_to_f32(sr1[g0]), b10 = q4_q3_bf16_to_f32(br1[g0]);
                const float s11 = q4_q3_bf16_to_f32(sr1[g1]), b11 = q4_q3_bf16_to_f32(br1[g1]);

                for (int t = 0; t < B; t++) {
                    int8x16_t xe0a = vld1q_s8(xqs[t].xev + g0 * 32), xe0b = vld1q_s8(xqs[t].xev + g0 * 32 + 16);
                    int8x16_t xo0a = vld1q_s8(xqs[t].xod + g0 * 32), xo0b = vld1q_s8(xqs[t].xod + g0 * 32 + 16);
                    int8x16_t xe1a = vld1q_s8(xqs[t].xev + g1 * 32), xe1b = vld1q_s8(xqs[t].xev + g1 * 32 + 16);
                    int8x16_t xo1a = vld1q_s8(xqs[t].xod + g1 * 32), xo1b = vld1q_s8(xqs[t].xod + g1 * 32 + 16);

                    int32x4_t d00 = vdupq_n_s32(0), d01 = vdupq_n_s32(0), d10 = vdupq_n_s32(0), d11 = vdupq_n_s32(0);
                    d00 = vusdotq_s32(d00, r0e0a, xe0a); d00 = vusdotq_s32(d00, r0e0b, xe0b);
                    d00 = vusdotq_s32(d00, r0o0a, xo0a); d00 = vusdotq_s32(d00, r0o0b, xo0b);
                    d01 = vusdotq_s32(d01, r0e1a, xe1a); d01 = vusdotq_s32(d01, r0e1b, xe1b);
                    d01 = vusdotq_s32(d01, r0o1a, xo1a); d01 = vusdotq_s32(d01, r0o1b, xo1b);

                    d10 = vusdotq_s32(d10, r1e0a, xe0a); d10 = vusdotq_s32(d10, r1e0b, xe0b);
                    d10 = vusdotq_s32(d10, r1o0a, xo0a); d10 = vusdotq_s32(d10, r1o0b, xo0b);
                    d11 = vusdotq_s32(d11, r1e1a, xe1a); d11 = vusdotq_s32(d11, r1e1b, xe1b);
                    d11 = vusdotq_s32(d11, r1o1a, xo1a); d11 = vusdotq_s32(d11, r1o1b, xo1b);

                    acc0[t] += s00 * xqs[t].sc[g0] * (float)vaddvq_s32(d00) + b00 * xqs[t].sx[g0];
                    acc0[t] += s01 * xqs[t].sc[g1] * (float)vaddvq_s32(d01) + b01 * xqs[t].sx[g1];
                    acc1[t] += s10 * xqs[t].sc[g0] * (float)vaddvq_s32(d10) + b10 * xqs[t].sx[g0];
                    acc1[t] += s11 * xqs[t].sc[g1] * (float)vaddvq_s32(d11) + b11 * xqs[t].sx[g1];
                }
            }
            for (int t = 0; t < B; t++) {
                y[(size_t)t * (size_t)M + (size_t)r0] = acc0[t];
                y[(size_t)t * (size_t)M + (size_t)r1] = acc1[t];
            }
        }
        return;
    }
#else
    (void)w_lo2; (void)w_hi1;
    const int ng = K >> 6;
    for (int t = 0; t < B; t++) {
        const float *xt = x + (size_t)t * (size_t)K;
        float *yt = y + (size_t)t * (size_t)M;
        for (int r = 0; r < M; r++) {
            float acc = 0.0f;
            for (int g = 0; g < ng; g++) {
                const float sc = q4_q3_bf16_to_f32(s_bf[r * ng + g]);
                const float bi = q4_q3_bf16_to_f32(b_bf[r * ng + g]);
                float dot = 0.0f, xsum = 0.0f;
                for (int i = 0; i < 64; i++) {
                    const float xv = xt[g * 64 + i];
                    const uint8_t q = q4_q3_unpack_one(proj, M, K, r, g * 64 + i);
                    dot  += (float)q * xv;
                    xsum += xv;
                }
                acc += sc * dot + bi * xsum;
            }
            yt[r] = acc;
        }
    }
#endif
}

/*
 * Full Q3_g64 expert forward pass: gate(512x2048) + up(512x2048) -> SwiGLU -> down(2048x512)
 */
static inline void q4_q3_expert_batch_cpu(
    const uint8_t *slab, const float *x, int B, float *y)
{
    if (B <= 0) return;
    while (B > Q4_Q3_MAX_BATCH) {
        q4_q3_expert_batch_cpu(slab, x, Q4_Q3_MAX_BATCH, y);
        x += (size_t)Q4_Q3_MAX_BATCH * 2048u;
        y += (size_t)Q4_Q3_MAX_BATCH * 2048u;
        B -= Q4_Q3_MAX_BATCH;
    }
    const uint8_t *p_gate = slab;
    const uint8_t *p_up   = slab + Q4_Q3_PROJ_BYTES;
    const uint8_t *p_down = slab + 2u * Q4_Q3_PROJ_BYTES;
    float gate_out[Q4_Q3_MAX_BATCH * 512];
    float up_out[Q4_Q3_MAX_BATCH * 512];
    q4_q3_proj_batch_cpu(p_gate, 512, 2048, x, B, gate_out);
    q4_q3_proj_batch_cpu(p_up,   512, 2048, x, B, up_out);
    for (int i = 0; i < B * 512; i++) {
        float g = gate_out[i];
        gate_out[i] = (g / (1.0f + expf(-g))) * up_out[i];
    }
    q4_q3_proj_batch_cpu(p_down, 2048, 512, gate_out, B, y);
}

#endif /* QWEN4_Q3_G64_H */
