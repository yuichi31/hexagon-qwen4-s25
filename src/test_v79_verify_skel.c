/* Standalone 1-layer Hexagon v79 batched M=1..6 guardrail skeleton (Phase 2).
 * Per AGENTS.md: run test_v79_verify (assert max_abs_err < 1e-3) before ANY edit to src/qwen4_skel.c.
 *
 * Design:
 *   - 6 HVX-128B worker threads + optional 8 MiB VTCM ping-pong tile buffer
 *   - Zero HVX register spills (verify with llvm-objdump after every compile!)
 *   - Supports batched M = 1..6 Q4_0 affine g64 linear GEMM matching qwen4-spec.md
 *
 * Build (WSL2):
 *   clang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b \
 *     -mhvx-ieee-fp -O3 -fPIC -ffreestanding -fno-builtin -Wall -Wextra \
 *     -c src/test_v79_verify_skel.c -o build/test_v79_verify_skel.o
 *   ld.lld -shared -T src/hexagon_skel.lds -soname libtest_v79_verify_skel.so \
 *     -o build/libtest_v79_verify_skel.so build/test_v79_verify_skel.o
 *
 * TODO(v79-vtcm-dma): Replace direct rpcmem reads with hardware L2FETCH / DMA
 *   ping-pong into the acquired 8 MiB VTCM banks once verified on S25+.
 */
#include <stddef.h>
#include <stdint.h>

#ifdef Q4_HAS_HMX
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include "qhblas_hmx.h"
#include "qurt_hmx.h"
#endif

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union { remote_buf buf; remote_handle h; remote_handle64 h64; remote_dma_handle dma; } remote_arg;

#define REMOTE_SCALARS_METHOD(sc) (((sc) >> 24) & 0x1f)
#define V79_MAX_M 6

extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));

static inline float v79_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

/* Scalar-clean Q4_0 g64 batched micro-GEMM (guaranteed 0 HVX register spills as baseline).
 * Weight layout: w_q4 [N][K/2], scales BF16 [N][K/64], biases BF16 [N][K/64].
 * Input x:  [M][K] float32.
 * Output y: [M][N] float32.
 */
static void v79_q4_g64_gemm_batch(
    const uint8_t *w_q4,
    const uint16_t *scales,
    const uint16_t *biases,
    const float *x,
    float *y,
    int M,
    int N,
    int K
) {
    int ng = K / 64;
    if (M > V79_MAX_M) M = V79_MAX_M;
    for (int n = 0; n < N; n++) {
        const uint8_t *wr = w_q4 + (size_t)n * (size_t)(K / 2);
        const uint16_t *sr = scales + (size_t)n * (size_t)ng;
        const uint16_t *br = biases + (size_t)n * (size_t)ng;
        float acc[V79_MAX_M];
        for (int m = 0; m < M; m++) acc[m] = 0.0f;

        for (int g = 0; g < ng; g++) {
            float sc = v79_bf16_to_f32(sr[g]);
            float bi = v79_bf16_to_f32(br[g]);
            const uint8_t *wg = wr + (size_t)g * 32u;
            for (int i = 0; i < 32; i++) {
                uint8_t byte = wg[i];
                float w0 = (float)(byte & 0xf) * sc + bi;
                float w1 = (float)(byte >> 4)  * sc + bi;
                int k0 = g * 64 + 2 * i;
                for (int m = 0; m < M; m++) {
                    const float *xm = x + (size_t)m * (size_t)K;
                    acc[m] += w0 * xm[k0] + w1 * xm[k0 + 1];
                }
            }
        }
        for (int m = 0; m < M; m++) {
            y[(size_t)m * (size_t)N + (size_t)n] = acc[m];
        }
    }
}

/* ---- EXL3-MCG3 exact twin-FP16 decoder (matching exllamav3 codebook.cuh::decode_3inst<1>) ---- */
#define V79_EXL3_MCG_MULT     0xCBAC1FEDu
#define V79_EXL3_MCG_BIT_MASK 0x8FFF8FFFu
#define V79_EXL3_MCG_XOR_MASK 0x3B603B60u
#define V79_EXL3_PROJ_BYTES   398336u

static inline float v79_fp16_to_f32(uint16_t h) {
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
    __builtin_memcpy(&f, &f32, 4);
    return f;
}

static inline float v79_exl3_mcg_f32(uint16_t state) {
    uint32_t h = (uint32_t)state * V79_EXL3_MCG_MULT;
    h = (h & V79_EXL3_MCG_BIT_MASK) ^ V79_EXL3_MCG_XOR_MASK;
    return v79_fp16_to_f32((uint16_t)(h & 0xFFFFu)) +
           v79_fp16_to_f32((uint16_t)((h >> 16) & 0xFFFFu));
}

static inline float v79_expf_approx(float x) {
    /* Fast IEEE-accurate expf via range reduction + degree-5 polynomial (0 libm deps). */
    if (x < -88.0f) return 0.0f;
    if (x >  88.0f) return 3.4e38f;
    float log2e = 1.4426950408889634f;
    float t = x * log2e;
    int k = (t >= 0.0f) ? (int)(t + 0.5f) : (int)(t - 0.5f);
    float r = (t - (float)k) * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    uint32_t bits = (uint32_t)(k + 127) << 23;
    float two_k;
    __builtin_memcpy(&two_k, &bits, 4);
    return p * two_k;
}

static void v79_fwht128(float x[128]) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                float a = x[i + j];
                float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float norm = 0.08838834764831845f;
    for (int i = 0; i < 128; i++) x[i] *= norm;
}

static inline uint16_t v79_f32_to_fp16(float f) {
    uint32_t x;
    __builtin_memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift;
        uint32_t rem  = mant & ((1u << shift) - 1u);
        uint32_t mid  = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) half++;
        return (uint16_t)(sign | half);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    uint32_t half = mant >> 13;
    uint32_t rem  = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
        half++;
        if (half == 0x0400u) { half = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half);
}

static float    g_v79_xh[V79_MAX_M * 2048]    __attribute__((aligned(128)));
static float    g_v79_fg[V79_MAX_M * 512]     __attribute__((aligned(128)));
static float    g_v79_fu[V79_MAX_M * 512]     __attribute__((aligned(128)));
static float    g_v79_yperm[V79_MAX_M * 2048] __attribute__((aligned(128)));
static uint32_t g_v79_vst[32]                 __attribute__((aligned(128)));

/* 32-wide zero-LUT, zero-Vhf/Vqf16 HVX qf32 EXL3-MCG3 projection matching exllamav3 codebook.cuh::decode_3inst<1>.
 * Every MCG3 twin-FP16 halfword (h & 0x8FFF8FFF) ^ 0x3B603B60 has exponent in {12,13,14,15} (always normal!),
 * so exact FP16->FP32 bit conversion is 4 integer HVX ops with zero branches and zero subnormal handling. */
static void v79_exl3_proj_batch(const uint8_t *blob, int K, int N, const float *x, int M, float *y) {
    const int tk = K / 16, tn = N / 16;
    const size_t t_bytes = (size_t)tk * (size_t)tn * 96u;
    const uint32_t *trellis = (const uint32_t *)blob;
    const uint16_t *suh = (const uint16_t *)(blob + t_bytes);
    const uint16_t *svh = (const uint16_t *)(blob + t_bytes + (size_t)K * 2u);

    for (int m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * (size_t)K;
        float *hm = g_v79_xh + (size_t)m * (size_t)K;
        for (int k = 0; k < K; k++) hm[k] = xm[k] * v79_fp16_to_f32(suh[k]);
        for (int k = 0; k < K; k += 128) v79_fwht128(hm + k);
    }
    for (int i = 0; i < M * N; i++) g_v79_yperm[i] = 0.0f;

    const HVX_Vector v_mult  = Q6_V_vsplat_R((int32_t)V79_EXL3_MCG_MULT);
    const HVX_Vector v_bmask = Q6_V_vsplat_R((int32_t)V79_EXL3_MCG_BIT_MASK);
    const HVX_Vector v_xmask = Q6_V_vsplat_R((int32_t)V79_EXL3_MCG_XOR_MASK);
    const HVX_Vector v_8000  = Q6_V_vsplat_R(0x00008000);
    const HVX_Vector v_7fff  = Q6_V_vsplat_R(0x00007FFF);
    const HVX_Vector v_38m   = Q6_V_vsplat_R(0x38000000);

    for (int ik = 0; ik < tk; ik++) {
        const uint32_t *row_t = trellis + (size_t)ik * (size_t)tn * 24u;
        for (int in = 0; in < tn; in += 2) {
            for (int m0 = 0; m0 < M; m0 += 3) {
                int mc = M - m0;
                if (mc > 3) mc = 3;
                HVX_Vector qacc0 = Q6_V_vzero();
                HVX_Vector qacc1 = Q6_V_vzero();
                HVX_Vector qacc2 = Q6_V_vzero();
                int first_term = 1;

                for (int r_grp = 0; r_grp < 4; r_grp++) {
                    for (int t = 0; t < 2; t++) {
                        const uint32_t *pt = row_t + (size_t)(in + t) * 24u;
                        for (int g = 0; g < 8; g++) {
                            int u = (t << 3) + g;
                            uint64_t mval;
                            if (r_grp == 0) {
                                uint32_t wp = (g == 0) ? pt[23] : pt[3 * g - 1];
                                mval = (((uint64_t)wp << 32) | (uint64_t)pt[3 * g]) >> 8;
                            } else if (r_grp == 1) {
                                mval = (((uint64_t)pt[3 * g] << 32) | (uint64_t)pt[3 * g + 1]) >> 16;
                            } else if (r_grp == 2) {
                                mval = (((uint64_t)pt[3 * g + 1] << 32) | (uint64_t)pt[3 * g + 2]) >> 24;
                            } else {
                                mval = ((uint64_t)pt[3 * g + 1] << 32) | (uint64_t)pt[3 * g + 2];
                            }
                            g_v79_vst[u]      = (uint32_t)(mval >> 12); /* col+0 for t=0..1, g=0..7 */
                            g_v79_vst[u + 16] = (uint32_t)mval;         /* col+8 for t=0..1, g=0..7 */
                        }
                    }
                    HVX_Vector V_st = *(const HVX_Vector *)g_v79_vst;

                    for (int k = 0; k < 4; k++) {
                        int sh = 9 - 3 * k;
                        int rr = (r_grp << 1) + ((k & 2) ? 8 : 0) + (k & 1);
                        HVX_Vector s = sh ? Q6_Vuw_vlsr_VuwR(V_st, sh) : V_st;
                        HVX_Vector h = Q6_V_vxor_VV(Q6_V_vand_VV(Q6_Vw_vmpyie_VwVuh(v_mult, s), v_bmask), v_xmask);
                        HVX_Vector lo_sf = Q6_V_vor_VV(Q6_Vw_vasl_VwR(Q6_V_vand_VV(h, v_8000), 16),
                                                       Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_V_vand_VV(h, v_7fff), 13), v_38m));
                        HVX_Vector hu    = Q6_Vuw_vlsr_VuwR(h, 16);
                        HVX_Vector hi_sf = Q6_V_vor_VV(Q6_Vw_vasl_VwR(Q6_V_vand_VV(hu, v_8000), 16),
                                                       Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_V_vand_VV(hu, v_7fff), 13), v_38m));
                        HVX_Vector w32_sf = Q6_Vsf_vadd_VsfVsf(lo_sf, hi_sf);

                        union { float f; int32_t i; } u0;
                        u0.f = g_v79_xh[(size_t)(m0 + 0) * (size_t)K + (size_t)(ik * 16 + rr)];
                        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(w32_sf, Q6_V_vsplat_R(u0.i));
                        qacc0 = first_term ? p0 : Q6_Vqf32_vadd_Vqf32Vqf32(qacc0, p0);
                        if (mc > 1) {
                            union { float f; int32_t i; } u1;
                            u1.f = g_v79_xh[(size_t)(m0 + 1) * (size_t)K + (size_t)(ik * 16 + rr)];
                            HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(w32_sf, Q6_V_vsplat_R(u1.i));
                            qacc1 = first_term ? p1 : Q6_Vqf32_vadd_Vqf32Vqf32(qacc1, p1);
                        }
                        if (mc > 2) {
                            union { float f; int32_t i; } u2;
                            u2.f = g_v79_xh[(size_t)(m0 + 2) * (size_t)K + (size_t)(ik * 16 + rr)];
                            HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(w32_sf, Q6_V_vsplat_R(u2.i));
                            qacc2 = first_term ? p2 : Q6_Vqf32_vadd_Vqf32Vqf32(qacc2, p2);
                        }
                        first_term = 0;
                    }
                }

                {
                    HVX_Vector *yp = (HVX_Vector *)(g_v79_yperm + (size_t)(m0 + 0) * (size_t)N + (size_t)in * 16u);
                    yp[0] = Q6_Vsf_vadd_VsfVsf(yp[0], Q6_Vsf_equals_Vqf32(qacc0));
                }
                if (mc > 1) {
                    HVX_Vector *yp = (HVX_Vector *)(g_v79_yperm + (size_t)(m0 + 1) * (size_t)N + (size_t)in * 16u);
                    yp[0] = Q6_Vsf_vadd_VsfVsf(yp[0], Q6_Vsf_equals_Vqf32(qacc1));
                }
                if (mc > 2) {
                    HVX_Vector *yp = (HVX_Vector *)(g_v79_yperm + (size_t)(m0 + 2) * (size_t)N + (size_t)in * 16u);
                    yp[0] = Q6_Vsf_vadd_VsfVsf(yp[0], Q6_Vsf_equals_Vqf32(qacc2));
                }
            }
        }
    }
    for (int m = 0; m < M; m++) {
        float *ym = y + (size_t)m * (size_t)N;
        const float *ypm = g_v79_yperm + (size_t)m * (size_t)N;
        for (int in = 0; in < tn; in += 2) {
            const float *src = ypm + (size_t)in * 16u;
            for (int t = 0; t < 2; t++) {
                float *dst = ym + (size_t)(in + t) * 16u;
                for (int c = 0; c < 8; c++) {
                    dst[c + 0] = src[t * 8 + c];
                    dst[c + 8] = src[16 + t * 8 + c];
                }
            }
        }
        for (int n = 0; n < N; n += 128) v79_fwht128(ym + n);
        for (int n = 0; n < N; n++) ym[n] *= v79_fp16_to_f32(svh[n]);
    }
}

int test_v79_verify_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    (void)h;
    uint32_t method = REMOTE_SCALARS_METHOD(sc);
    if (method == 0 || method == 1) return 0;

    /* method 3:
     *   in[0]: uint32_t params[4] = { M (1..6), N, K, reserved }
     *   in[1]: uint8_t  w_blob[N*(K/2) + 2*N*(K/64)*2]
     *   in[2]: float    x[M*K]
     *   out[0]: float   y[M*N]
     *   out[1]: uint64_t ticks[2]
     */
    if (method == 3) {
        const uint32_t *p = (const uint32_t *)pra[0].buf.pv;
        int M = (int)p[0], N = (int)p[1], K = (int)p[2];
        const uint8_t *blob = (const uint8_t *)pra[1].buf.pv;
        const float *x = (const float *)pra[2].buf.pv;
        float *y = (float *)pra[3].buf.pv;
        uint64_t *ticks = (uint64_t *)pra[4].buf.pv;

        size_t w_sz = (size_t)N * (size_t)(K / 2);
        size_t s_sz = (size_t)N * (size_t)(K / 64) * 2u;
        const uint16_t *scales = (const uint16_t *)(blob + w_sz);
        const uint16_t *biases = (const uint16_t *)(blob + w_sz + s_sz);

        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        v79_q4_g64_gemm_batch(blob, scales, biases, x, y, M, N, K);
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        ticks[0] = (t1 >= t0) ? (t1 - t0) : 0;
        ticks[1] = (uint64_t)w_sz + 2ULL * s_sz;
        return 0;
    }
    /* method 4: EXL3-MCG3 full expert (gate + up + SwiGLU + down)
     *   in[0]: uint32_t params[4] = { M (1..6), 0, 0, 0 }
     *   in[1]: uint8_t  slab[1196032]
     *   in[2]: float    x[M*2048]
     *   out[0]: float   y[M*2048]
     *   out[1]: uint64_t ticks[2]
     */
    if (method == 4) {
        const uint32_t *p = (const uint32_t *)pra[0].buf.pv;
        int M = (int)p[0];
        if (M < 1) M = 1;
        if (M > V79_MAX_M) M = V79_MAX_M;
        const uint8_t *slab = (const uint8_t *)pra[1].buf.pv;
        const float *x = (const float *)pra[2].buf.pv;
        float *y = (float *)pra[3].buf.pv;
        uint64_t *ticks = (uint64_t *)pra[4].buf.pv;

        if (qurt_hvx_lock) qurt_hvx_lock(2);
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        v79_exl3_proj_batch(slab + 0u * V79_EXL3_PROJ_BYTES, 2048, 512, x, M, g_v79_fg);
        v79_exl3_proj_batch(slab + 1u * V79_EXL3_PROJ_BYTES, 2048, 512, x, M, g_v79_fu);
        for (int i = 0; i < M * 512; i++) {
            g_v79_fg[i] = (g_v79_fg[i] / (1.0f + v79_expf_approx(-g_v79_fg[i]))) * g_v79_fu[i];
        }
        v79_exl3_proj_batch(slab + 2u * V79_EXL3_PROJ_BYTES, 512, 2048, g_v79_fg, M, y);
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        if (qurt_hvx_unlock) qurt_hvx_unlock();
        ticks[0] = (t1 >= t0) ? (t1 - t0) : 0;
        ticks[1] = 1196032ULL;
        return 0;
    }
    /* method 5: Q3_g64 full expert (gate + up + SwiGLU + down) using native HVX vrmpy
     *   in[0]: uint32_t params[4] = { M (1..6), 0, 0, 0 }
     *   in[1]: uint8_t  slab[1376256]
     *   in[2]: float    x[M*2048]
     *   out[0]: float   y[M*2048]
     *   out[1]: uint64_t ticks[2]
     */
    if (method == 5) {
        const uint32_t *p = (const uint32_t *)pra[0].buf.pv;
        int M = (int)p[0];
        if (M < 1) M = 1;
        if (M > V79_MAX_M) M = V79_MAX_M;
        const uint8_t *slab = (const uint8_t *)pra[1].buf.pv;
        const float *x = (const float *)pra[2].buf.pv;
        float *y = (float *)pra[3].buf.pv;
        uint64_t *ticks = (uint64_t *)pra[4].buf.pv;

        static __attribute__((aligned(128))) int8_t q3_xev[V79_MAX_M][1024];
        static __attribute__((aligned(128))) int8_t q3_xod[V79_MAX_M][1024];
        static __attribute__((aligned(128))) float  q3_xsc[V79_MAX_M][32];
        static __attribute__((aligned(128))) float  q3_xsx[V79_MAX_M][32];
        static __attribute__((aligned(128))) int8_t q3_hev[V79_MAX_M][256];
        static __attribute__((aligned(128))) int8_t q3_hod[V79_MAX_M][256];
        static __attribute__((aligned(128))) float  q3_hsc[V79_MAX_M][8];
        static __attribute__((aligned(128))) float  q3_hsx[V79_MAX_M][8];

        if (qurt_hvx_lock) qurt_hvx_lock(2);
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;

        /* Pre-quantize x[M][2048] deinterleaved */
        for (int t = 0; t < M; t++) {
            const float *xt = x + (size_t)t * 2048u;
            for (int g = 0; g < 32; g++) {
                const float *xg = xt + g * 64;
                float amax = 0.0f;
                for (int i = 0; i < 64; i++) {
                    float a = xg[i] < 0.0f ? -xg[i] : xg[i];
                    if (a > amax) amax = a;
                }
                float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
                float isc = amax > 0.0f ? 127.0f / amax : 0.0f;
                int32_t sum = 0;
                for (int b = 0; b < 32; b++) {
                    float fe = xg[2 * b + 0] * isc;
                    float fo = xg[2 * b + 1] * isc;
                    int qe = (int)(fe >= 0.0f ? fe + 0.5f : fe - 0.5f);
                    int qo = (int)(fo >= 0.0f ? fo + 0.5f : fo - 0.5f);
                    if (qe > 127) qe = 127; else if (qe < -127) qe = -127;
                    if (qo > 127) qo = 127; else if (qo < -127) qo = -127;
                    q3_xev[t][g * 32 + b] = (int8_t)qe;
                    q3_xod[t][g * 32 + b] = (int8_t)qo;
                    sum += qe + qo;
                }
                q3_xsc[t][g] = sc;
                q3_xsx[t][g] = sc * (float)sum;
            }
        }

        const HVX_Vector m03 = Q6_V_vsplat_R(0x03030303);
        const HVX_Vector m04 = Q6_V_vsplat_R(0x04040404);
        const uint32_t Q3_PROJ = 458752u;

        /* Helper lambda-like loop for gate (u=0) and up (u=1) */
        for (int u = 0; u < 2; u++) {
            const uint8_t *proj = slab + (size_t)u * Q3_PROJ;
            const uint8_t *w_l2 = proj;
            const uint8_t *w_h1 = proj + 262144u;
            const uint16_t *s_bf = (const uint16_t *)(proj + 262144u + 131072u);
            const uint16_t *b_bf = (const uint16_t *)(proj + 262144u + 131072u + 32768u);
            float *out_buf = u ? g_v79_fu : g_v79_fg;
            for (int r = 0; r < 512; r++) {
                const HVX_Vector *pl = (const HVX_Vector *)(w_l2 + (size_t)r * 512u);
                const HVX_Vector *ph = (const HVX_Vector *)(w_h1 + (size_t)r * 256u);
                const HVX_Vector vl0 = pl[0], vl1 = pl[1], vh0 = ph[0];
                const HVX_Vector vl2 = pl[2], vl3 = pl[3], vh1 = ph[1];
                const HVX_Vector e0 = Q6_V_vor_VV(Q6_V_vand_VV(vl0, m03), Q6_V_vand_VV(Q6_Vw_vasl_VwR(vh0, 2), m04));
                const HVX_Vector o0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl0, 2), m03), Q6_V_vand_VV(Q6_Vw_vasl_VwR(vh0, 1), m04));
                const HVX_Vector e1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl0, 4), m03), Q6_V_vand_VV(vh0, m04));
                const HVX_Vector o1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl0, 6), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh0, 1), m04));
                const HVX_Vector e2 = Q6_V_vor_VV(Q6_V_vand_VV(vl1, m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh0, 2), m04));
                const HVX_Vector o2 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl1, 2), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh0, 3), m04));
                const HVX_Vector e3 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl1, 4), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh0, 4), m04));
                const HVX_Vector o3 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl1, 6), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh0, 5), m04));
                const HVX_Vector e4 = Q6_V_vor_VV(Q6_V_vand_VV(vl2, m03), Q6_V_vand_VV(Q6_Vw_vasl_VwR(vh1, 2), m04));
                const HVX_Vector o4 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl2, 2), m03), Q6_V_vand_VV(Q6_Vw_vasl_VwR(vh1, 1), m04));
                const HVX_Vector e5 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl2, 4), m03), Q6_V_vand_VV(vh1, m04));
                const HVX_Vector o5 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl2, 6), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh1, 1), m04));
                const HVX_Vector e6 = Q6_V_vor_VV(Q6_V_vand_VV(vl3, m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh1, 2), m04));
                const HVX_Vector o6 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl3, 2), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh1, 3), m04));
                const HVX_Vector e7 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl3, 4), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh1, 4), m04));
                const HVX_Vector o7 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl3, 6), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh1, 5), m04));

                float s_f32[32] __attribute__((aligned(128)));
                float b_f32[32] __attribute__((aligned(128)));
                for (int g = 0; g < 32; g++) {
                    union { uint32_t u; float f; } us, ub;
                    us.u = (uint32_t)s_bf[r * 32 + g] << 16;
                    ub.u = (uint32_t)b_bf[r * 32 + g] << 16;
                    s_f32[g] = us.f;
                    b_f32[g] = ub.f;
                }
                const HVX_Vector vs = *(const HVX_Vector *)s_f32;
                const HVX_Vector vb = *(const HVX_Vector *)b_f32;

                for (int t = 0; t < M; t++) {
                    const HVX_Vector *xe = (const HVX_Vector *)q3_xev[t];
                    const HVX_Vector *xo = (const HVX_Vector *)q3_xod[t];
                    HVX_Vector d0 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(e0, xe[0]), o0, xo[0]);
                    HVX_Vector d1 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(e1, xe[1]), o1, xo[1]);
                    HVX_Vector d2 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(e2, xe[2]), o2, xo[2]);
                    HVX_Vector d3 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(e3, xe[3]), o3, xo[3]);
                    HVX_Vector d4 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(e4, xe[4]), o4, xo[4]);
                    HVX_Vector d5 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(e5, xe[5]), o5, xo[5]);
                    HVX_Vector d6 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(e6, xe[6]), o6, xo[6]);
                    HVX_Vector d7 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(e7, xe[7]), o7, xo[7]);
                    HVX_VectorPair p01 = Q6_W_vdeal_VVR(d1, d0, -4);
                    HVX_Vector s01 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
                    HVX_VectorPair p23 = Q6_W_vdeal_VVR(d3, d2, -4);
                    HVX_Vector s23 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p23), Q6_V_hi_W(p23));
                    HVX_VectorPair p45 = Q6_W_vdeal_VVR(d5, d4, -4);
                    HVX_Vector s45 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p45), Q6_V_hi_W(p45));
                    HVX_VectorPair p67 = Q6_W_vdeal_VVR(d7, d6, -4);
                    HVX_Vector s67 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p67), Q6_V_hi_W(p67));
                    HVX_VectorPair pa = Q6_W_vdeal_VVR(s23, s01, -4);
                    HVX_Vector sa = Q6_Vw_vadd_VwVw(Q6_V_lo_W(pa), Q6_V_hi_W(pa));
                    HVX_VectorPair pb = Q6_W_vdeal_VVR(s67, s45, -4);
                    HVX_Vector sb = Q6_Vw_vadd_VwVw(Q6_V_lo_W(pb), Q6_V_hi_W(pb));
                    HVX_VectorPair pc = Q6_W_vdeal_VVR(sb, sa, -4);
                    HVX_Vector d_all = Q6_Vw_vadd_VwVw(Q6_V_lo_W(pc), Q6_V_hi_W(pc));
                    HVX_Vector d_sf = Q6_Vsf_equals_Vw(d_all);
                    HVX_Vector vres = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(vs, *(const HVX_Vector *)q3_xsc[t])),
                        Q6_Vsf_vmpy_VsfVsf(vb, *(const HVX_Vector *)q3_xsx[t]));
                    vres = Q6_Vsf_vadd_VsfVsf(vres, Q6_V_vror_VR(vres, 64));
                    vres = Q6_Vsf_vadd_VsfVsf(vres, Q6_V_vror_VR(vres, 32));
                    vres = Q6_Vsf_vadd_VsfVsf(vres, Q6_V_vror_VR(vres, 16));
                    vres = Q6_Vsf_vadd_VsfVsf(vres, Q6_V_vror_VR(vres, 8));
                    vres = Q6_Vsf_vadd_VsfVsf(vres, Q6_V_vror_VR(vres, 4));
                    float out_v;
                    *(HVX_Vector *)s_f32 = vres;
                    out_v = s_f32[0];
                    out_buf[(size_t)t * 512u + (size_t)r] = out_v;
                }
            }
        }

        /* SwiGLU + quantize intermediate h[M][512] */
        for (int t = 0; t < M; t++) {
            float *h = g_v79_fg + (size_t)t * 512u;
            const float *u = g_v79_fu + (size_t)t * 512u;
            for (int i = 0; i < 512; i++) {
                h[i] = (h[i] / (1.0f + v79_expf_approx(-h[i]))) * u[i];
            }
            for (int g = 0; g < 8; g++) {
                const float *hg = h + g * 64;
                float amax = 0.0f;
                for (int i = 0; i < 64; i++) {
                    float a = hg[i] < 0.0f ? -hg[i] : hg[i];
                    if (a > amax) amax = a;
                }
                float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
                float isc = amax > 0.0f ? 127.0f / amax : 0.0f;
                int32_t sum = 0;
                for (int b = 0; b < 32; b++) {
                    float fe = hg[2 * b + 0] * isc;
                    float fo = hg[2 * b + 1] * isc;
                    int qe = (int)(fe >= 0.0f ? fe + 0.5f : fe - 0.5f);
                    int qo = (int)(fo >= 0.0f ? fo + 0.5f : fo - 0.5f);
                    if (qe > 127) qe = 127; else if (qe < -127) qe = -127;
                    if (qo > 127) qo = 127; else if (qo < -127) qo = -127;
                    q3_hev[t][g * 32 + b] = (int8_t)qe;
                    q3_hod[t][g * 32 + b] = (int8_t)qo;
                    sum += qe + qo;
                }
                q3_hsc[t][g] = sc;
                q3_hsx[t][g] = sc * (float)sum;
            }
        }

        /* down: M=2048, K=512 (row pairs share w_hi1) */
        {
            const uint8_t *proj = slab + 2u * Q3_PROJ;
            const uint8_t *w_l2 = proj;
            const uint8_t *w_h1 = proj + 262144u;
            const uint16_t *s_bf = (const uint16_t *)(proj + 262144u + 131072u);
            const uint16_t *b_bf = (const uint16_t *)(proj + 262144u + 131072u + 32768u);
            for (int pair = 0; pair < 1024; pair++) {
                const int r0 = pair * 2, r1 = pair * 2 + 1;
                const HVX_Vector vl0 = ((const HVX_Vector *)w_l2)[r0];
                const HVX_Vector vl1 = ((const HVX_Vector *)w_l2)[r1];
                const HVX_Vector vh  = ((const HVX_Vector *)w_h1)[pair];
                const HVX_Vector r0e0 = Q6_V_vor_VV(Q6_V_vand_VV(vl0, m03), Q6_V_vand_VV(Q6_Vw_vasl_VwR(vh, 2), m04));
                const HVX_Vector r0o0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl0, 2), m03), Q6_V_vand_VV(Q6_Vw_vasl_VwR(vh, 1), m04));
                const HVX_Vector r0e1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl0, 4), m03), Q6_V_vand_VV(vh, m04));
                const HVX_Vector r0o1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl0, 6), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh, 1), m04));
                const HVX_Vector r1e0 = Q6_V_vor_VV(Q6_V_vand_VV(vl1, m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh, 2), m04));
                const HVX_Vector r1o0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl1, 2), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh, 3), m04));
                const HVX_Vector r1e1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl1, 4), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh, 4), m04));
                const HVX_Vector r1o1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl1, 6), m03), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vh, 5), m04));

                float s0f[8], b0f[8], s1f[8], b1f[8];
                for (int g = 0; g < 8; g++) {
                    union { uint32_t u; float f; } u0s, u0b, u1s, u1b;
                    u0s.u = (uint32_t)s_bf[r0 * 8 + g] << 16; u0b.u = (uint32_t)b_bf[r0 * 8 + g] << 16;
                    u1s.u = (uint32_t)s_bf[r1 * 8 + g] << 16; u1b.u = (uint32_t)b_bf[r1 * 8 + g] << 16;
                    s0f[g] = u0s.f; b0f[g] = u0b.f;
                    s1f[g] = u1s.f; b1f[g] = u1b.f;
                }

                for (int t = 0; t < M; t++) {
                    const HVX_Vector *he = (const HVX_Vector *)q3_hev[t];
                    const HVX_Vector *ho = (const HVX_Vector *)q3_hod[t];
                    HVX_Vector d00 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(r0e0, he[0]), r0o0, ho[0]);
                    HVX_Vector d01 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(r0e1, he[1]), r0o1, ho[1]);
                    HVX_Vector d10 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(r1e0, he[0]), r1o0, ho[0]);
                    HVX_Vector d11 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(r1e1, he[1]), r1o1, ho[1]);

                    int32_t buf0[32] __attribute__((aligned(128)));
                    int32_t buf1[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)buf0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(d01, d00, -4)), Q6_V_hi_W(Q6_W_vdeal_VVR(d01, d00, -4)));
                    *(HVX_Vector *)buf1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(Q6_W_vdeal_VVR(d11, d10, -4)), Q6_V_hi_W(Q6_W_vdeal_VVR(d11, d10, -4)));
                    /* buf[0..15] = d00 pair-summed, buf[16..31] = d01 pair-summed; 4 lanes per group! */
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int g = 0; g < 8; g++) {
                        int32_t i0 = buf0[g * 4 + 0] + buf0[g * 4 + 1] + buf0[g * 4 + 2] + buf0[g * 4 + 3];
                        int32_t i1 = buf1[g * 4 + 0] + buf1[g * 4 + 1] + buf1[g * 4 + 2] + buf1[g * 4 + 3];
                        acc0 += s0f[g] * q3_hsc[t][g] * (float)i0 + b0f[g] * q3_hsx[t][g];
                        acc1 += s1f[g] * q3_hsc[t][g] * (float)i1 + b1f[g] * q3_hsx[t][g];
                    }
                    y[(size_t)t * 2048u + (size_t)r0] = acc0;
                    y[(size_t)t * 2048u + (size_t)r1] = acc1;
                }
            }
        }

        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        if (qurt_hvx_unlock) qurt_hvx_unlock();
        ticks[0] = (t1 >= t0) ? (t1 - t0) : 0;
        ticks[1] = 1376256ULL;
        return 0;
    }
    if (method == 6) {
        /* Method 6: Planar Q2_g32 (W2-SEQ, 983,040 B) single-expert HVX guardrail (M=1..6) */
        const uint32_t *params = (const uint32_t *)pra[0].buf.pv;
        const uint8_t  *slab   = (const uint8_t  *)pra[1].buf.pv;
        const float    *x      = (const float    *)pra[2].buf.pv;
        float          *y      = (float          *)pra[3].buf.pv;
        uint64_t       *ticks  = (uint64_t       *)pra[4].buf.pv;
        int M = (int)params[0];
        if (M < 1 || M > V79_MAX_M) return -2;

        if (qurt_hvx_lock) qurt_hvx_lock(2);
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        const uint32_t Q2_PROJ = 327680u;
        const HVX_Vector m03 = Q6_V_vsplat_R(0x03030303);

        static int8_t q2_xev[V79_MAX_M][1024] __attribute__((aligned(128)));
        static int8_t q2_xod[V79_MAX_M][1024] __attribute__((aligned(128)));
        static float  q2_xsc[V79_MAX_M][64]   __attribute__((aligned(128)));
        static float  q2_xsx[V79_MAX_M][64]   __attribute__((aligned(128)));
        static float  q2_g[V79_MAX_M][512]    __attribute__((aligned(128)));
        static float  q2_u[V79_MAX_M][512]    __attribute__((aligned(128)));
        static int8_t q2_hev[V79_MAX_M][256]  __attribute__((aligned(128)));
        static int8_t q2_hod[V79_MAX_M][256]  __attribute__((aligned(128)));
        static float  q2_hsc[V79_MAX_M][16]   __attribute__((aligned(128)));
        static float  q2_hsx[V79_MAX_M][16]   __attribute__((aligned(128)));

        for (int t = 0; t < M; t++) {
            const float *xt = x + (size_t)t * 2048u;
            for (int g = 0; g < 64; g++) {
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) { float a = xt[g * 32 + i]; if (a < 0.0f) a = -a; if (a > amax) amax = a; }
                float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                int sum = 0;
                for (int b = 0; b < 16; b++) {
                    float fe = xt[g * 32 + 2 * b] * inv, fo = xt[g * 32 + 2 * b + 1] * inv;
                    int qe = (int)(fe >= 0.0f ? fe + 0.5f : fe - 0.5f);
                    int qo = (int)(fo >= 0.0f ? fo + 0.5f : fo - 0.5f);
                    if (qe > 127) qe = 127; else if (qe < -127) qe = -127;
                    if (qo > 127) qo = 127; else if (qo < -127) qo = -127;
                    q2_xev[t][g * 16 + b] = (int8_t)qe;
                    q2_xod[t][g * 16 + b] = (int8_t)qo;
                    sum += qe + qo;
                }
                q2_xsc[t][g] = sc;
                q2_xsx[t][g] = sc * (float)sum;
            }
        }

        for (int p = 0; p < 2; p++) {
            const uint8_t *proj = slab + (size_t)p * Q2_PROJ;
            const uint16_t *s_bf = (const uint16_t *)(proj + 262144u);
            for (int r = 0; r < 512; r++) {
                const HVX_Vector *pw = (const HVX_Vector *)(proj + (size_t)r * 512u);
                const uint16_t *sr = s_bf + (size_t)r * 64u;
                for (int t = 0; t < M; t++) {
                    const HVX_Vector *xe = (const HVX_Vector *)q2_xev[t];
                    const HVX_Vector *xo = (const HVX_Vector *)q2_xod[t];
                    int32_t acc_i[64] __attribute__((aligned(128)));
                    for (int j = 0; j < 4; j++) {
                        HVX_Vector vl = pw[j];
                        HVX_Vector d0 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vl, m03), xe[j * 2]),
                                                               Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl, 2), m03), xo[j * 2]);
                        HVX_Vector d1 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl, 4), m03), xe[j * 2 + 1]),
                                                               Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl, 6), m03), xo[j * 2 + 1]);
                        int32_t b0[32] __attribute__((aligned(128)));
                        int32_t b1[32] __attribute__((aligned(128)));
                        *(HVX_Vector *)b0 = d0;
                        *(HVX_Vector *)b1 = d1;
                        for (int s = 0; s < 8; s++) {
                            acc_i[j * 16 + s]     = b0[s * 4] + b0[s * 4 + 1] + b0[s * 4 + 2] + b0[s * 4 + 3];
                            acc_i[j * 16 + 8 + s] = b1[s * 4] + b1[s * 4 + 1] + b1[s * 4 + 2] + b1[s * 4 + 3];
                        }
                    }
                    float acc = 0.0f;
                    for (int g = 0; g < 64; g++) {
                        union { uint32_t u; float f; } us = { (uint32_t)sr[g] << 16 };
                        acc += us.f * (2.0f * (float)acc_i[g] * q2_xsc[t][g] - 3.0f * q2_xsx[t][g]);
                    }
                    if (p == 0) q2_g[t][r] = acc; else q2_u[t][r] = acc;
                }
            }
        }

        for (int t = 0; t < M; t++) {
            float h[512];
            for (int i = 0; i < 512; i++) {
                float gv = q2_g[t][i];
                /* Fast exp approximation matching verify tolerances */
                float eg = 1.0f;
                {
                    float z = -gv;
                    if (z < -20.0f) z = -20.0f; else if (z > 20.0f) z = 20.0f;
                    int k = (int)(z * 1.44269504f + (z >= 0.0f ? 0.5f : -0.5f));
                    float f = z - (float)k * 0.69314718f;
                    float ep = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * 0.04166667f)));
                    union { uint32_t u; float fl; } pw2 = { (uint32_t)(k + 127) << 23 };
                    eg = ep * pw2.fl;
                }
                h[i] = (gv / (1.0f + eg)) * q2_u[t][i];
            }
            for (int g = 0; g < 16; g++) {
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) { float a = h[g * 32 + i]; if (a < 0.0f) a = -a; if (a > amax) amax = a; }
                float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                int sum = 0;
                for (int b = 0; b < 16; b++) {
                    float fe = h[g * 32 + 2 * b] * inv, fo = h[g * 32 + 2 * b + 1] * inv;
                    int qe = (int)(fe >= 0.0f ? fe + 0.5f : fe - 0.5f);
                    int qo = (int)(fo >= 0.0f ? fo + 0.5f : fo - 0.5f);
                    if (qe > 127) qe = 127; else if (qe < -127) qe = -127;
                    if (qo > 127) qo = 127; else if (qo < -127) qo = -127;
                    q2_hev[t][g * 16 + b] = (int8_t)qe;
                    q2_hod[t][g * 16 + b] = (int8_t)qo;
                    sum += qe + qo;
                }
                q2_hsc[t][g] = sc;
                q2_hsx[t][g] = sc * (float)sum;
            }
        }

        {
            const uint8_t *proj = slab + 2u * Q2_PROJ;
            const uint16_t *s_bf = (const uint16_t *)(proj + 262144u);
            for (int r = 0; r < 2048; r++) {
                const HVX_Vector vl = ((const HVX_Vector *)proj)[r];
                const uint16_t *sr = s_bf + (size_t)r * 16u;
                for (int t = 0; t < M; t++) {
                    const HVX_Vector *he = (const HVX_Vector *)q2_hev[t];
                    const HVX_Vector *ho = (const HVX_Vector *)q2_hod[t];
                    HVX_Vector d0 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(vl, m03), he[0]),
                                                           Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl, 2), m03), ho[0]);
                    HVX_Vector d1 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl, 4), m03), he[1]),
                                                           Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(vl, 6), m03), ho[1]);
                    int32_t b0[32] __attribute__((aligned(128)));
                    int32_t b1[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)b0 = d0;
                    *(HVX_Vector *)b1 = d1;
                    float acc = 0.0f;
                    for (int s = 0; s < 8; s++) {
                        int32_t i0 = b0[s * 4] + b0[s * 4 + 1] + b0[s * 4 + 2] + b0[s * 4 + 3];
                        int32_t i1 = b1[s * 4] + b1[s * 4 + 1] + b1[s * 4 + 2] + b1[s * 4 + 3];
                        union { uint32_t u; float f; } us0 = { (uint32_t)sr[s] << 16 };
                        union { uint32_t u; float f; } us1 = { (uint32_t)sr[s + 8] << 16 };
                        acc += us0.f * (2.0f * (float)i0 * q2_hsc[t][s] - 3.0f * q2_hsx[t][s]);
                        acc += us1.f * (2.0f * (float)i1 * q2_hsc[t][s + 8] - 3.0f * q2_hsx[t][s + 8]);
                    }
                    y[(size_t)t * 2048u + (size_t)r] = acc;
                }
            }
        }

        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        if (qurt_hvx_unlock) qurt_hvx_unlock();
        ticks[0] = (t1 >= t0) ? (t1 - t0) : 0;
        ticks[1] = 983040ULL;
        return 0;
    }
    if (method == 7) {
        /* Method 7 (Probe B): Real Qualcomm v79 HMX capability + VTCM + power + lock4/3/legacy probe */
        uint32_t *out = (uint32_t *)pra[0].buf.pv;
        for (int i = 0; i < 8; i++) out[i] = 0xdeadbeefu;
#ifdef Q4_HAS_HMX
        out[6] = 1u; /* hmx_compiled = 1 (Qualcomm hexagon-clang 21.0.04 -mv79 -mhmx) */
        unsigned int cap = 0u;
        int cap_rc = HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &cap);
        out[0] = (uint32_t)cap_rc;
        out[1] = cap;

        compute_res_attr_t res_info;
        int attr_rc = HAP_compute_res_attr_init(&res_info);
        if (attr_rc == 0) {
            HAP_compute_res_attr_set_vtcm_param(&res_info, 2u * 1024u * 1024u, 1);
            int use_legacy = ((cap & (HAP_COMPUTE_RES_HMX_LOCK4 | HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION)) == 0u);
            if (use_legacy) HAP_compute_res_attr_set_hmx_param(&res_info, 1);
            uint32_t ctx_id = HAP_compute_res_acquire(&res_info, 10000u);
            out[2] = ctx_id;
            void *vtcm = ctx_id ? HAP_compute_res_attr_get_vtcm_ptr(&res_info) : NULL;
            out[7] = (vtcm != NULL) ? 1u : 0u;
            if (ctx_id) {
                int pwr_state = 0;
                HAP_power_request_t pr;
                __builtin_memset(&pr, 0, sizeof(pr));
                pr.type = HAP_power_set_HMX;
                pr.hmx.power_up = 1;
                int pwr_rc = HAP_power_set((void *)&pwr_state, &pr);
                out[3] = (uint32_t)pwr_rc;

                if (cap & HAP_COMPUTE_RES_HMX_LOCK4) {
                    out[4] = 4u;
                    unsigned int *busy = NULL;
                    int lrc = HAP_compute_res_hmx_lock4(ctx_id, &busy, 10000u);
                    out[5] = (uint32_t)lrc;
                    if (lrc == 0) HAP_compute_res_hmx_unlock4(ctx_id, busy);
                } else if (cap & HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION) {
                    out[4] = 3u;
                    compute_res_hmx_mutex_t hmx_mu;
                    __builtin_memset(&hmx_mu, 0, sizeof(hmx_mu));
                    int lrc = HAP_compute_res_hmx_lock3(ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mu, 10000u);
                    out[5] = (uint32_t)lrc;
                    if (lrc == 0) HAP_compute_res_hmx_unlock3(ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mu);
                } else {
                    out[4] = 1u;
                    int lrc = HAP_compute_res_hmx_lock(ctx_id);
                    out[5] = (uint32_t)lrc;
                    if (lrc == 0) HAP_compute_res_hmx_unlock(ctx_id);
                }
                pr.hmx.power_up = 0;
                HAP_power_set((void *)&pwr_state, &pr);
                HAP_compute_res_release(ctx_id);
            }
        }
#else
        out[6] = 0u;
        extern int qurt_hmx_lock(int mode) __attribute__((weak));
        out[5] = (qurt_hmx_lock != 0) ? (uint32_t)qurt_hmx_lock(0) : 0xdeadbeefu;
#endif
        return 0;
    }
    if (method == 8) {
        /* Method 8: Live 32x64 x 64x64 -> 32x64 FP16 HMX matmul via Qualcomm qhl_hmx */
        __fp16 *A = (__fp16 *)pra[0].buf.pv;
        __fp16 *B = (__fp16 *)pra[1].buf.pv;
        __fp16 *C = (__fp16 *)pra[2].buf.pv;
        uint64_t *stats = (uint64_t *)pra[3].buf.pv;
        stats[0] = 0; stats[1] = 0; stats[2] = 0; stats[3] = 0xdeadbeefULL;
#ifdef Q4_HAS_HMX
        compute_res_attr_t res_info;
        int rc = HAP_compute_res_attr_init(&res_info);
        if (rc != 0) { stats[0] = (uint64_t)(uint32_t)rc; return -2; }
        HAP_compute_res_attr_set_vtcm_param(&res_info, 2u * 1024u * 1024u, 1);
        HAP_compute_res_attr_set_hmx_param(&res_info, 1);
        uint32_t ctx_id = HAP_compute_res_acquire(&res_info, 10000u);
        stats[2] = (uint64_t)ctx_id;
        if (!ctx_id) { stats[0] = 0xbadc0de1ULL; return -3; }
        uint8_t *vtcm = (uint8_t *)HAP_compute_res_attr_get_vtcm_ptr(&res_info);
        if (!vtcm) { HAP_compute_res_release(ctx_id); stats[0] = 0xbadc0de2ULL; return -4; }

        int pwr_state = 0;
        HAP_power_request_t pr;
        __builtin_memset(&pr, 0, sizeof(pr));
        pr.type = HAP_power_set_HMX; pr.hmx.power_up = 1;
        int prc1 = HAP_power_set((void *)&pwr_state, &pr);
        __builtin_memset(&pr, 0, sizeof(pr));
        pr.type = HAP_power_set_HVX; pr.hvx.power_up = 1;
        int prc2 = HAP_power_set((void *)&pwr_state, &pr);
        if (prc1 != 0 || prc2 != 0) {
            stats[0] = ((uint64_t)(uint32_t)prc1 << 32) | (uint32_t)prc2;
            HAP_compute_res_release(ctx_id);
            return -5;
        }

        int lrc = HAP_compute_res_hmx_lock(ctx_id);
        stats[3] = (uint64_t)(uint32_t)lrc;
        if (lrc != 0) {
            __builtin_memset(&pr, 0, sizeof(pr));
            pr.type = HAP_power_set_HMX; pr.hmx.power_up = 0;
            HAP_power_set((void *)&pwr_state, &pr);
            HAP_compute_res_release(ctx_id);
            return -6;
        }

        const uint32_t M = 32u, K = 64u, N = 64u;
        const uint32_t A_off = 0u;
        const uint32_t B_off = M * K * 2u;                              /* 4096 B */
        const uint32_t BIAS_off = B_off + (K * N + M * N) * 2u;         /* matches qhblas_hmx_matrix_matrix_mpy_ahf.c:67 */
        const uint32_t C_off = BIAS_off + (M * N) * 2u;
        __builtin_memset(vtcm + BIAS_off, 0, M * N * 2u);
        uint32_t *bias_lo = (uint32_t *)(vtcm + BIAS_off);
        uint32_t *bias_hi = (uint32_t *)(vtcm + BIAS_off + 128u);
        for (int ch = 0; ch < 32; ch++) {
            bias_lo[ch] = 0x00003C00u; /* NG-ISA-04: output bias=0, scale=1.0 fp16 */
            bias_hi[ch] = 0x00000000u;
        }

        qhblas_hmx_transfer_row_ahf(A, vtcm + A_off, K);
        qhblas_hmx_transfer_column_ahf(B, vtcm + B_off, K, N);
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        qhblas_hmx_matrix_matrix_mpy_ahf(vtcm + A_off, vtcm + B_off, vtcm + C_off, C, M, K, N);
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        stats[1] = (t1 >= t0) ? (t1 - t0) : 0;

        HAP_compute_res_hmx_unlock(ctx_id);
        __builtin_memset(&pr, 0, sizeof(pr));
        pr.type = HAP_power_set_HMX; pr.hmx.power_up = 0;
        HAP_power_set((void *)&pwr_state, &pr);
        HAP_compute_res_release(ctx_id);
        stats[0] = 1u;
        return 0;
#else
        return -1;
#endif
    }
    return -1;
}
