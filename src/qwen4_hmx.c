/* Hexagon v79 HMX Hardware Matmul module for libqwen4_skel.so.
 *
 * Compiled separately with Qualcomm Hexagon SDK 6.7.0.2 (hexagon-clang 21.0.04 -mv79 -mhmx)
 * and linked with MSYS2-compiled build/qwen4_skel.o so qwen4_skel.o keeps HVX_VMEM_R29 <= 91.
 *
 * Verified live on Samsung Galaxy S25+ (One UI 8, unsigned CDSP PD):
 *   Method 8 (32x64 x 64x64 FP16): invoke_rc=0x0 lock_rc=0x0 max_abs_err=0.00780 snr_db=73.17 ticks=75
 */
#include <stddef.h>
#include <stdint.h>

#ifdef Q4_HAS_HMX
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include "qhblas_hmx.h"
#include "qurt_hmx.h"
#endif

static uint32_t g_hmx_ctx = 0u;
static uint8_t *g_hmx_vtcm = 0;
static uint32_t g_hmx_vtcm_sz = 0u;
static int      g_hmx_ready = 0;
static int      g_hmx_gemm_enabled = 0; /* Keep off until Q4->FP16 dequant is HVX-vectorized (scalar was 32s @ M=39) */

int q4_hmx_is_enabled(void) {
    return g_hmx_gemm_enabled;
}

static inline float q4_hmx_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

int q4_hmx_init(uint32_t vtcm_rctx, void *vtcm_base, uint32_t vtcm_sz, uint32_t scratch_used_bytes) {
#ifdef Q4_HAS_HMX
    if (!vtcm_rctx || !vtcm_base) return -1;
    uint32_t start_off = (scratch_used_bytes + 4095u) & ~4095u;
    if (vtcm_sz <= start_off || (vtcm_sz - start_off) < (512u * 1024u)) return -2;

    g_hmx_ctx     = vtcm_rctx;
    g_hmx_vtcm    = (uint8_t *)vtcm_base + start_off;
    g_hmx_vtcm_sz = vtcm_sz - start_off;

    /* Bug A fix: do NOT power on HMX rail unless g_hmx_gemm_enabled != 0 */
    if (!g_hmx_gemm_enabled) {
        g_hmx_ready = 0;
        return 0;
    }

    int pwr_state = 0;
    HAP_power_request_t pr;
    __builtin_memset(&pr, 0, sizeof(pr));
    pr.type = HAP_power_set_HMX;
    pr.hmx.power_up = 1;
    int prc1 = HAP_power_set((void *)&pwr_state, &pr);

    __builtin_memset(&pr, 0, sizeof(pr));
    pr.type = HAP_power_set_HVX;
    pr.hvx.power_up = 1;
    int prc2 = HAP_power_set((void *)&pwr_state, &pr);

    if (prc1 != 0 || prc2 != 0) return -3;

    g_hmx_ctx     = vtcm_rctx;
    g_hmx_vtcm    = (uint8_t *)vtcm_base + start_off;
    g_hmx_vtcm_sz = vtcm_sz - start_off;
    g_hmx_ready   = 1;
    return 0;
#else
    (void)vtcm_rctx; (void)vtcm_base; (void)vtcm_sz; (void)scratch_used_bytes;
    return -1;
#endif
}

void q4_hmx_shutdown(void) {
#ifdef Q4_HAS_HMX
    if (g_hmx_ready) {
        int pwr_state = 0;
        HAP_power_request_t pr;
        __builtin_memset(&pr, 0, sizeof(pr));
        pr.type = HAP_power_set_HMX;
        pr.hmx.power_up = 0;
        HAP_power_set((void *)&pwr_state, &pr);
        g_hmx_ready = 0;
        g_hmx_ctx = 0u;
        g_hmx_vtcm = 0;
        g_hmx_vtcm_sz = 0u;
    }
#endif
}

int q4_hmx_q4_gemm_large(int B, int M, int K,
                         const float *X,
                         const uint8_t *W,
                         const uint16_t *S,
                         const uint16_t *Bptr,
                         float *Y) {
#ifdef Q4_HAS_HMX
    if (!g_hmx_gemm_enabled || !g_hmx_ready || !g_hmx_vtcm || !X || !W || !S || !Bptr || !Y) return -1;
    if (B < 16 || B > 64 || (M & 63) != 0 || (K & 63) != 0 || K < 256 || K > 8192) return -1;

    const int K_blk = (K <= 1024) ? K : 1024;
    if ((K % K_blk) != 0) return -1;

    /* VTCM layout (128B aligned), sized for max K_blk = 1024 (<= ~332 KiB total):
     *   A_fp16  [32 * K_blk] FP16         (64 KiB)
     *   B_fp16  [K_blk * 64] FP16         (128 KiB)
     *   C_fp16  [32 * 64] FP16            (4 KiB)
     *   vtcm_A  [32 * K_blk] FP16         (64 KiB)
     *   vtcm_B  [(K_blk + 32) * 64] FP16  (132 KiB)
     *   bias    [32 * 64] FP16            (4 KiB, directly after vtcm_B!)
     *   vtcm_C  [32 * 64] FP16            (4 KiB)
     */
    const uint32_t a_raw_bytes  = 32u * (uint32_t)K_blk * 2u;
    const uint32_t b_raw_bytes  = (uint32_t)K_blk * 64u * 2u;
    const uint32_t c_out_bytes  = 32u * 64u * 2u;
    const uint32_t vtcm_a_bytes = a_raw_bytes;
    const uint32_t vtcm_b_bytes = ((uint32_t)K_blk + 32u) * 64u * 2u;
    const uint32_t bias_bytes   = 32u * 64u * 2u;
    const uint32_t vtcm_c_bytes = 32u * 64u * 2u;
    const uint32_t need = a_raw_bytes + b_raw_bytes + c_out_bytes + vtcm_a_bytes + vtcm_b_bytes + bias_bytes + vtcm_c_bytes + 1024u;
    if (need > g_hmx_vtcm_sz) return -1;

    uint8_t *p = g_hmx_vtcm;
    __fp16  *A_fp16 = (__fp16 *)p; p += (a_raw_bytes + 127u) & ~127u;
    __fp16  *B_fp16 = (__fp16 *)p; p += (b_raw_bytes + 127u) & ~127u;
    __fp16  *C_fp16 = (__fp16 *)p; p += (c_out_bytes + 127u) & ~127u;
    uint8_t *vtcm_A = p;           p += (vtcm_a_bytes + 127u) & ~127u;
    uint8_t *vtcm_B = p;           p += vtcm_b_bytes; /* bias immediately follows at offset (K_blk*64 + 32*64)*2 */
    uint8_t *vtcm_bias = p;        p += bias_bytes;
    uint8_t *vtcm_C = p;

    int lrc = HAP_compute_res_hmx_lock(g_hmx_ctx);
    if (lrc != 0) return -1;

    /* NG-ISA-04: identity bias/scale block (output bias = 0, scale = 1.0 fp16) */
    __builtin_memset(vtcm_bias, 0, bias_bytes);
    uint32_t *bias_lo = (uint32_t *)vtcm_bias;
    uint32_t *bias_hi = (uint32_t *)(vtcm_bias + 128u);
    for (int ch = 0; ch < 32; ch++) {
        bias_lo[ch] = 0x00003C00u;
        bias_hi[ch] = 0x00000000u;
    }

    const int ng = K >> 6;
    const int k_half = K >> 1;

    for (int k0 = 0; k0 < K; k0 += K_blk) {
        for (int b0 = 0; b0 < B; b0 += 32) {
            int nb = B - b0;
            if (nb > 32) nb = 32;

            for (int db = 0; db < nb; db++) {
                const float *xrow = X + (size_t)(b0 + db) * (size_t)K + (size_t)k0;
                __fp16 *arow = A_fp16 + (size_t)db * (size_t)K_blk;
                for (int kk = 0; kk < K_blk; kk++) arow[kk] = (__fp16)xrow[kk];
            }
            if (nb < 32) {
                __builtin_memset(A_fp16 + (size_t)nb * (size_t)K_blk, 0, (size_t)(32 - nb) * (size_t)K_blk * 2u);
            }
            qhblas_hmx_transfer_row_ahf(A_fp16, vtcm_A, (uint32_t)K_blk);

            for (int n0 = 0; n0 < M; n0 += 64) {
                for (int dn = 0; dn < 64; dn++) {
                    const uint8_t  *wr = W    + (size_t)(n0 + dn) * (size_t)k_half + (size_t)(k0 >> 1);
                    const uint16_t *sr = S    + (size_t)(n0 + dn) * (size_t)ng + (size_t)(k0 >> 6);
                    const uint16_t *br = Bptr + (size_t)(n0 + dn) * (size_t)ng + (size_t)(k0 >> 6);
                    for (int g = 0; g < (K_blk >> 6); g++) {
                        float sc = q4_hmx_bf16_to_f32(sr[g]);
                        float bi = q4_hmx_bf16_to_f32(br[g]);
                        const uint8_t *wg = wr + (size_t)g * 32u;
                        int kk_base = g * 64;
                        for (int i = 0; i < 32; i++) {
                            uint8_t by = wg[i];
                            B_fp16[(size_t)(kk_base + 2 * i)     * 64u + (size_t)dn] = (__fp16)((float)(by & 0x0fu) * sc + bi);
                            B_fp16[(size_t)(kk_base + 2 * i + 1) * 64u + (size_t)dn] = (__fp16)((float)(by >> 4)    * sc + bi);
                        }
                    }
                }
                qhblas_hmx_transfer_column_ahf(B_fp16, vtcm_B, (uint32_t)K_blk, 64u);
                qhblas_hmx_matrix_matrix_mpy_ahf(vtcm_A, vtcm_B, vtcm_C, C_fp16, 32u, (uint32_t)K_blk, 64u);

                if (k0 == 0) {
                    for (int db = 0; db < nb; db++) {
                        float *yrow = Y + (size_t)(b0 + db) * (size_t)M + (size_t)n0;
                        const __fp16 *crow = C_fp16 + (size_t)db * 64u;
                        for (int dn = 0; dn < 64; dn++) yrow[dn] = (float)crow[dn];
                    }
                } else {
                    for (int db = 0; db < nb; db++) {
                        float *yrow = Y + (size_t)(b0 + db) * (size_t)M + (size_t)n0;
                        const __fp16 *crow = C_fp16 + (size_t)db * 64u;
                        for (int dn = 0; dn < 64; dn++) yrow[dn] += (float)crow[dn];
                    }
                }
            }
        }
    }

    HAP_compute_res_hmx_unlock(g_hmx_ctx);
    return 0;
#else
    (void)B; (void)M; (void)K; (void)X; (void)W; (void)S; (void)Bptr; (void)Y;
    return -1;
#endif
}
