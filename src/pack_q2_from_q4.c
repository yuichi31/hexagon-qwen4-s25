/* Streaming multi-threaded Planar Q2_g32 (W2-SEQ, 0.983 MB/exp) packer with GSQ-RCO
 * symmetric scale & coordinate refinement over {-3, -1, +1, +3}.
 *
 * Accepts either raw Q4_g64 (1,769,472 B/exp) or Q4Q3G641 (1,376,256 B/exp) input!
 *
 * Usage:
 *   pack_q2_from_q4 --single <in_slab> <out_q2_slab>
 *   pack_q2_from_q4 <in_experts.bin> <out_experts_q2.bin> [nthreads=6]
 *
 * Build (MSYS2 Clang64):
 *   clang -O3 -pthread -Wall -Wextra src/pack_q2_from_q4.c -lm -o build/pack_q2_from_q4.exe
 */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <unistd.h>
#endif

#include "qwen4_q2_g32.h"
#include "qwen4_q3_g64.h"

#define Q4_PROJ_W     524288u
#define Q4_PROJ_S     32768u
#define Q4_PROJ_BYTES 589824u
#define Q4_SLAB_BYTES 1769472u

static inline void quant_g32_w2seq_gsq(const float vals[32], uint8_t q_out[32], uint16_t *s_out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
        float a = fabsf(vals[i]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-12f) {
        memset(q_out, 0, 32);
        *s_out = 0;
        return;
    }

    static const float shrinks[6] = { 1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f };
    float best_err = 1e30f;
    uint16_t best_s = 0;
    uint8_t best_q[32];
    memset(best_q, 0, sizeof(best_q));

    for (int si = 0; si < 6; si++) {
        float sc0 = (amax * shrinks[si]) / 3.0f;
        uint16_t s_bf = q4_q2_f32_to_bf16(sc0);
        float sc = q4_q2_bf16_to_f32(s_bf);
        if (sc <= 0.0f) continue;

        /* 1 GSQ-RCO coordinate refinement step: assign levels -> solve least-squares s -> re-assign */
        uint8_t q[32];
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 32; i++) {
            int qi = (int)lrintf(((vals[i] / sc) + 3.0f) * 0.5f);
            if (qi < 0) qi = 0; else if (qi > 3) qi = 3;
            q[i] = (uint8_t)qi;
            float lv = (float)(2 * qi - 3);
            num += vals[i] * lv;
            den += lv * lv;
        }
        if (den > 0.0f && num > 0.0f) {
            s_bf = q4_q2_f32_to_bf16(num / den);
            sc = q4_q2_bf16_to_f32(s_bf);
        }
        float err = 0.0f;
        for (int i = 0; i < 32; i++) {
            int qi = (int)lrintf(((vals[i] / sc) + 3.0f) * 0.5f);
            if (qi < 0) qi = 0; else if (qi > 3) qi = 3;
            q[i] = (uint8_t)qi;
            float d = vals[i] - sc * (float)(2 * qi - 3);
            err += d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_s = s_bf;
            memcpy(best_q, q, 32);
        }
    }
    *s_out = best_s;
    memcpy(q_out, best_q, 32);
}

static inline void dequant_q4_g64_row32(const uint8_t *proj, int K, int r, int g32, float out[32]) {
    int ng64 = K >> 6;
    int g64 = g32 >> 1;
    const uint8_t *wg = proj + ((size_t)r * (size_t)ng64 + (size_t)g64) * 32u + (size_t)(g32 & 1) * 16u;
    const uint16_t *sr = (const uint16_t *)(proj + Q4_PROJ_W);
    const uint16_t *br = (const uint16_t *)(proj + Q4_PROJ_W + Q4_PROJ_S);
    float sc = q4_q2_bf16_to_f32(sr[(size_t)r * (size_t)ng64 + (size_t)g64]);
    float bi = q4_q2_bf16_to_f32(br[(size_t)r * (size_t)ng64 + (size_t)g64]);
    for (int i = 0; i < 16; i++) {
        uint8_t by = wg[i];
        out[2 * i]     = (float)(by & 0x0fu) * sc + bi;
        out[2 * i + 1] = (float)(by >> 4)    * sc + bi;
    }
}

static void pack_q2_proj_from_any(const uint8_t *src_proj, int is_q3, int M, int K, uint8_t *dst_proj) {
    memset(dst_proj, 0, Q4_Q2_PROJ_BYTES);
    uint8_t *w_lo2 = dst_proj;
    uint16_t *s_dst = (uint16_t *)(dst_proj + Q4_Q2_PROJ_W2);
    const int ng = K >> 5;

    const uint16_t *q3_s = (const uint16_t *)(src_proj + Q4_Q3_PROJ_W2 + Q4_Q3_PROJ_W1);
    const uint16_t *q3_b = (const uint16_t *)(src_proj + Q4_Q3_PROJ_W2 + Q4_Q3_PROJ_W1 + Q4_Q3_PROJ_S);
    const int ng64 = K >> 6;

    for (int r = 0; r < M; r++) {
        for (int g = 0; g < ng; g++) {
            float vals[32];
            if (is_q3) {
                size_t g64_idx = (size_t)r * (size_t)ng64 + (size_t)(g >> 1);
                float sc = q4_q3_bf16_to_f32(q3_s[g64_idx]);
                float bi = q4_q3_bf16_to_f32(q3_b[g64_idx]);
                for (int i = 0; i < 32; i++) {
                    uint8_t q3 = q4_q3_unpack_one(src_proj, M, K, r, g * 32 + i);
                    vals[i] = (float)q3 * sc + bi;
                }
            } else {
                dequant_q4_g64_row32(src_proj, K, r, g, vals);
            }
            uint8_t q[32];
            uint16_t s_bf = 0;
            quant_g32_w2seq_gsq(vals, q, &s_bf);
            s_dst[(size_t)r * (size_t)ng + (size_t)g] = s_bf;

            for (int i = 0; i < 32; i++) {
                int k = g * 32 + i;
                int c = k >> 8;
                int in_blk = k & 255;
                int b = in_blk >> 1;
                int is_odd = in_blk & 1;
                uint8_t ql = q[i] & 3u;
                if (K == 2048) {
                    int j = c >> 1;
                    int cs = c & 1;
                    int shift_lo = (cs * 2 + is_odd) * 2;
                    w_lo2[(size_t)r * 512u + (size_t)j * 128u + (size_t)b] |= (uint8_t)(ql << shift_lo);
                } else {
                    int shift_lo = (c * 2 + is_odd) * 2;
                    w_lo2[(size_t)r * 128u + (size_t)b] |= (uint8_t)(ql << shift_lo);
                }
            }
        }
    }
}

static void pack_q2_slab(const uint8_t *src, int is_q3, uint8_t *dst) {
    size_t sp = is_q3 ? Q4_Q3_PROJ_BYTES : Q4_PROJ_BYTES;
    pack_q2_proj_from_any(src,            is_q3, 512,  2048, dst);
    pack_q2_proj_from_any(src + sp,       is_q3, 512,  2048, dst + Q4_Q2_PROJ_BYTES);
    pack_q2_proj_from_any(src + 2u * sp,  is_q3, 2048, 512,  dst + 2u * Q4_Q2_PROJ_BYTES);
}

typedef struct {
    FILE *fi;
    FILE *fo;
    pthread_mutex_t io_mu;
    int is_q3;
    uint64_t in_hdr;
    size_t in_stride;
    uint32_t total;
    _Atomic uint32_t next_idx;
    _Atomic uint32_t done_cnt;
} pack_ctx_t;

static void *pack_worker(void *arg) {
    pack_ctx_t *c = (pack_ctx_t *)arg;
    uint8_t *src = (uint8_t *)malloc(c->in_stride);
    uint8_t *dst = (uint8_t *)malloc(Q4_Q2_SLAB_BYTES);
    if (!src || !dst) { free(src); free(dst); return NULL; }

    for (;;) {
        uint32_t idx = atomic_fetch_add(&c->next_idx, 1u);
        if (idx >= c->total) break;

        pthread_mutex_lock(&c->io_mu);
        fseek(c->fi, (long)(c->in_hdr + (uint64_t)idx * c->in_stride), SEEK_SET);
        size_t nr = fread(src, 1, c->in_stride, c->fi);
        pthread_mutex_unlock(&c->io_mu);
        if (nr != c->in_stride) { fprintf(stderr, "Short read at idx=%u\n", idx); break; }

        pack_q2_slab(src, c->is_q3, dst);
        if (idx == 0) {
            const uint16_t *q3_s = (const uint16_t *)(src + Q4_Q3_PROJ_W2 + Q4_Q3_PROJ_W1);
            const uint16_t *q3_b = (const uint16_t *)(src + Q4_Q3_PROJ_W2 + Q4_Q3_PROJ_W1 + Q4_Q3_PROJ_S);
            double dot = 0.0, na = 0.0, nb = 0.0;
            float min_v = 1e30f, max_v = -1e30f;
            for (int r = 0; r < 64; r++) {
                for (int k = 0; k < 2048; k++) {
                    float a;
                    if (c->is_q3) {
                        size_t gi = (size_t)r * 32u + (size_t)(k >> 6);
                        a = (float)q4_q3_unpack_one(src, 512, 2048, r, k) * q4_q3_bf16_to_f32(q3_s[gi]) + q4_q3_bf16_to_f32(q3_b[gi]);
                    } else {
                        float tmp32[32];
                        dequant_q4_g64_row32(src, 2048, r, k >> 5, tmp32);
                        a = tmp32[k & 31];
                    }
                    float b = q4_q2_unpack_one(dst, 512, 2048, r, k);
                    if (a < min_v) min_v = a;
                    if (a > max_v) max_v = a;
                    dot += (double)a * (double)b;
                    na  += (double)a * (double)a;
                    nb  += (double)b * (double)b;
                }
            }
            double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
            printf("[Q2_g32] expert 0 gate verify: cos=%.5f (min_orig=%.4f max_orig=%.4f)\n", cos_sim, min_v, max_v);
            fflush(stdout);
        }

        pthread_mutex_lock(&c->io_mu);
        fseek(c->fo, (long)(Q4_Q2_HDR_BYTES + (uint64_t)idx * Q4_Q2_SLAB_BYTES), SEEK_SET);
        size_t nw = fwrite(dst, 1, Q4_Q2_SLAB_BYTES, c->fo);
        pthread_mutex_unlock(&c->io_mu);
        if (nw != Q4_Q2_SLAB_BYTES) { fprintf(stderr, "Short write at idx=%u\n", idx); break; }

        uint32_t d = atomic_fetch_add(&c->done_cnt, 1u) + 1u;
        if ((d & 255u) == 0 || d == c->total) {
            printf("[Q2_g32] %u / %u experts packed (%.1f%%)\n", d, c->total, 100.0 * (double)d / (double)c->total);
            fflush(stdout);
        }
    }
    free(src);
    free(dst);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--single") == 0) {
        FILE *fi = fopen(argv[2], "rb");
        if (!fi) { perror("fopen in"); return 1; }
        fseek(fi, 0, SEEK_END);
        long sz = ftell(fi);
        fseek(fi, 0, SEEK_SET);
        int is_q3 = (sz == (long)Q4_Q3_SLAB_BYTES);
        size_t in_stride = is_q3 ? Q4_Q3_SLAB_BYTES : Q4_SLAB_BYTES;
        uint8_t *src = (uint8_t *)malloc(in_stride);
        uint8_t *dst = (uint8_t *)malloc(Q4_Q2_SLAB_BYTES);
        if (!src || !dst || fread(src, 1, in_stride, fi) != in_stride) { fclose(fi); free(src); free(dst); return 2; }
        fclose(fi);
        pack_q2_slab(src, is_q3, dst);
        FILE *fo = fopen(argv[3], "wb");
        if (!fo || fwrite(dst, 1, Q4_Q2_SLAB_BYTES, fo) != Q4_Q2_SLAB_BYTES) { if (fo) fclose(fo); free(src); free(dst); return 3; }
        fclose(fo);
        free(src);
        free(dst);
        printf("Packed single %s -> %s (%s, %u B)\n", argv[2], argv[3], is_q3 ? "Q3->Q2" : "Q4->Q2", Q4_Q2_SLAB_BYTES);
        return 0;
    }

    if (argc < 3) {
        fprintf(stderr, "Usage: %s --single <in_slab> <out_q2_slab>\n", argv[0]);
        fprintf(stderr, "   or: %s <in_experts.bin> <out_experts_q2.bin> [nthreads=6]\n", argv[0]);
        return 1;
    }
    int nthreads = (argc >= 4) ? atoi(argv[3]) : 6;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 16) nthreads = 16;

    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror("fopen input"); return 2; }
    uint8_t magic[8] = {0};
    fread(magic, 1, 8, fi);
    int is_q3 = (memcmp(magic, Q4_Q3_MAGIC, 8) == 0);
    fseek(fi, 0, SEEK_SET);

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { perror("fopen output"); fclose(fi); return 3; }

    uint8_t hdr[Q4_Q2_HDR_BYTES];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, Q4_Q2_MAGIC, 8);
    uint32_t u32[6] = { 1u, 40u, 256u, Q4_Q2_SLAB_BYTES, Q4_Q2_PROJ_BYTES, 32u };
    memcpy(hdr + 8, u32, sizeof(u32));
    fwrite(hdr, 1, sizeof(hdr), fo);

    pack_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.fi = fi;
    ctx.fo = fo;
    pthread_mutex_init(&ctx.io_mu, NULL);
    ctx.is_q3 = is_q3;
    ctx.in_hdr = is_q3 ? Q4_Q3_HDR_BYTES : 0u;
    ctx.in_stride = is_q3 ? Q4_Q3_SLAB_BYTES : Q4_SLAB_BYTES;
    ctx.total = 40u * 256u;

    pthread_t th[16];
    for (int t = 0; t < nthreads; t++) pthread_create(&th[t], NULL, pack_worker, &ctx);
    for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);

    pthread_mutex_destroy(&ctx.io_mu);
    fclose(fi);
    fclose(fo);
    printf("DONE: %s (%u experts x %u B = %.2f GiB)\n",
           argv[2], ctx.total, Q4_Q2_SLAB_BYTES,
           ((double)Q4_Q2_HDR_BYTES + (double)ctx.total * Q4_Q2_SLAB_BYTES) / (1024.0 * 1024.0 * 1024.0));
    return 0;
}
