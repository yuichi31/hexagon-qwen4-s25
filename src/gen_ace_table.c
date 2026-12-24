/* Fast multi-threaded native ARM64/host ACE (80 KiB) table generator.
 * Streams qwen4_experts_q3.bin (Q4Q3G641, 4096 B hdr, 1,376,256 B/expert) directly on S25+
 * plus optional qwen4_dense_q4.bin (Q4DENSE1) for BF16 mlp.gate row norms.
 *
 * Emits "Q4ACE001" (81,984 B) matching src/qwen4_routing.h:q4_ace_load() and scripts/gen_ace_table.py.
 *
 * Usage:
 *   gen_ace_table <qwen4_experts_q3.bin> <qwen4_dense_q4.bin|-> <out_ace.bin> [nthreads=6]
 */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen4_q3_g64.h"

#define ACE_MAGIC     "Q4ACE001"
#define ACE_HDR_BYTES 64
#define N_LAYERS      40
#define N_EXPERTS     256

static inline double proj_fro2_q3(const uint8_t *proj, int M, int K) {
    const uint8_t *w_lo2 = proj;
    const uint8_t *w_hi1 = proj + Q4_Q3_PROJ_W2;
    const uint16_t *s_u16 = (const uint16_t *)(proj + Q4_Q3_PROJ_W2 + Q4_Q3_PROJ_W1);
    const uint16_t *b_u16 = (const uint16_t *)(proj + Q4_Q3_PROJ_W2 + Q4_Q3_PROJ_W1 + Q4_Q3_PROJ_S);
    const int ng = K >> 6;
    double sum2 = 0.0;

    for (int r = 0; r < M; r++) {
        for (int g = 0; g < ng; g++) {
            float sc = q4_q3_bf16_to_f32(s_u16[(size_t)r * (size_t)ng + (size_t)g]);
            float bi = q4_q3_bf16_to_f32(b_u16[(size_t)r * (size_t)ng + (size_t)g]);
            int k_base = g << 6;
            int qsum = 0, q2sum = 0;
            for (int i = 0; i < 64; i++) {
                int k = k_base + i;
                int c = k >> 8;
                int in_blk = k & 255;
                int b = in_blk >> 1;
                int is_odd = in_blk & 1;
                int q_lo, q_hi;
                if (K == 2048) {
                    uint8_t by_lo = w_lo2[(size_t)r * 512u + (size_t)(c >> 1) * 128u + (size_t)b];
                    uint8_t by_hi = w_hi1[(size_t)r * 256u + (size_t)(c >> 2) * 128u + (size_t)b];
                    q_lo = (by_lo >> (((c & 1) * 2 + is_odd) * 2)) & 3;
                    q_hi = (by_hi >> ((c & 3) * 2 + is_odd)) & 1;
                } else {
                    uint8_t by_lo = w_lo2[(size_t)r * 128u + (size_t)b];
                    uint8_t by_hi = w_hi1[(size_t)(r >> 1) * 128u + (size_t)b];
                    q_lo = (by_lo >> ((c * 2 + is_odd) * 2)) & 3;
                    q_hi = (by_hi >> ((r & 1) * 4 + c * 2 + is_odd)) & 1;
                }
                int q = q_lo | (q_hi << 2);
                qsum  += q;
                q2sum += q * q;
            }
            /* sum((sc*q + bi)^2) = sc^2 * q2sum + 2*sc*bi*qsum + 64*bi^2 */
            sum2 += (double)sc * (double)sc * (double)q2sum
                  + 2.0 * (double)sc * (double)bi * (double)qsum
                  + 64.0 * (double)bi * (double)bi;
        }
    }
    return sum2;
}

typedef struct {
    FILE *fi;
    pthread_mutex_t io_mu;
    float gsp[N_LAYERS][N_EXPERTS];
    _Atomic uint32_t next_idx;
    _Atomic uint32_t done_cnt;
} ace_ctx_t;

static void *ace_worker(void *arg) {
    ace_ctx_t *c = (ace_ctx_t *)arg;
    uint8_t *slab = (uint8_t *)malloc(Q4_Q3_SLAB_BYTES);
    if (!slab) return NULL;
    const uint32_t total = N_LAYERS * N_EXPERTS;

    for (;;) {
        uint32_t idx = atomic_fetch_add(&c->next_idx, 1u);
        if (idx >= total) break;
        pthread_mutex_lock(&c->io_mu);
        fseeko(c->fi, (off_t)Q4_Q3_HDR_BYTES + (off_t)idx * (off_t)Q4_Q3_SLAB_BYTES, SEEK_SET);
        size_t nr = fread(slab, 1, Q4_Q3_SLAB_BYTES, c->fi);
        pthread_mutex_unlock(&c->io_mu);
        if (nr != Q4_Q3_SLAB_BYTES) { fprintf(stderr, "Short read at idx=%u\n", idx); break; }

        double g2 = proj_fro2_q3(slab,                          512,  2048);
        double u2 = proj_fro2_q3(slab + Q4_Q3_PROJ_BYTES,       512,  2048);
        double d2 = proj_fro2_q3(slab + 2u * Q4_Q3_PROJ_BYTES,  2048, 512);
        double score = sqrt(d2 > 1e-12 ? d2 : 1e-12) * sqrt((g2 + u2) > 1e-12 ? (g2 + u2) : 1e-12);
        c->gsp[idx / N_EXPERTS][idx % N_EXPERTS] = (float)score;

        uint32_t d = atomic_fetch_add(&c->done_cnt, 1u) + 1u;
        if ((d & 1023u) == 0 || d == total) {
            printf("[ACE] %u / %u experts scanned (%.1f%%)\n", d, total, 100.0 * (double)d / (double)total);
            fflush(stdout);
        }
    }
    free(slab);
    return NULL;
}

static int load_rcr_from_dense(const char *dense_path, float rcr[N_LAYERS][N_EXPERTS]) {
    if (!dense_path || !dense_path[0] || strcmp(dense_path, "-") == 0) return 0;
    FILE *f = fopen(dense_path, "rb");
    if (!f) return 0;
    char magic[8];
    uint64_t hdr_len = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "Q4DENSE1", 8) != 0 ||
        fread(&hdr_len, 8, 1, f) != 1 || hdr_len > (16u << 20)) {
        fclose(f);
        return 0;
    }
    char *hdr = (char *)malloc(hdr_len + 1);
    if (!hdr || fread(hdr, 1, hdr_len, f) != hdr_len) { free(hdr); fclose(f); return 0; }
    hdr[hdr_len] = 0;

    int found = 0;
    uint16_t *wbuf = (uint16_t *)malloc((size_t)N_EXPERTS * 2048u * sizeof(uint16_t));
    if (!wbuf) { free(hdr); fclose(f); return 0; }

    for (int l = 0; l < N_LAYERS; l++) {
        char key[128];
        snprintf(key, sizeof(key), "\"language_model.model.layers.%d.mlp.gate.weight\"", l);
        const char *p = strstr(hdr, key);
        if (!p) continue;
        const char *po = strstr(p, "\"offset\":");
        const char *ps = strstr(p, "\"size\":");
        if (!po || !ps) continue;
        unsigned long long off = strtoull(po + 9, NULL, 10);
        unsigned long long sz  = strtoull(ps + 7, NULL, 10);
        if (sz != (unsigned long long)N_EXPERTS * 2048u * 2u) continue;
        fseeko(f, (off_t)off, SEEK_SET);
        if (fread(wbuf, 1, (size_t)sz, f) != (size_t)sz) continue;
        double mean_n = 0.0;
        for (int e = 0; e < N_EXPERTS; e++) {
            const uint16_t *wr = wbuf + (size_t)e * 2048u;
            double s2 = 0.0;
            for (int k = 0; k < 2048; k++) {
                float v = q4_q3_bf16_to_f32(wr[k]);
                s2 += (double)v * (double)v;
            }
            float nrm = (float)sqrt(s2);
            rcr[l][e] = nrm;
            mean_n += (double)nrm;
        }
        mean_n /= (double)N_EXPERTS;
        float inv = (mean_n > 1e-8) ? (float)(1.0 / mean_n) : 1.0f;
        for (int e = 0; e < N_EXPERTS; e++) rcr[l][e] *= inv;
        found++;
    }
    free(wbuf);
    free(hdr);
    fclose(f);
    return (found == N_LAYERS) ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <qwen4_experts_q3.bin> <qwen4_dense_q4.bin|-> <out_ace.bin> [nthreads=6]\n", argv[0]);
        return 1;
    }
    int nthreads = (argc >= 5) ? atoi(argv[4]) : 6;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 16) nthreads = 16;

    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror("fopen experts"); return 2; }
    uint8_t hdr[Q4_Q3_HDR_BYTES];
    if (fread(hdr, 1, sizeof(hdr), fi) != sizeof(hdr) || memcmp(hdr, Q4_Q3_MAGIC, 8) != 0) {
        fprintf(stderr, "Not a Q4Q3G641 file: %s\n", argv[1]);
        fclose(fi);
        return 3;
    }

    static ace_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.fi = fi;
    pthread_mutex_init(&ctx.io_mu, NULL);

    pthread_t th[16];
    for (int t = 0; t < nthreads; t++) pthread_create(&th[t], NULL, ace_worker, &ctx);
    for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
    pthread_mutex_destroy(&ctx.io_mu);
    fclose(fi);

    for (int l = 0; l < N_LAYERS; l++) {
        double sum = 0.0;
        for (int e = 0; e < N_EXPERTS; e++) sum += (double)ctx.gsp[l][e];
        double mean = sum / (double)N_EXPERTS;
        float inv = (mean > 1e-8) ? (float)(1.0 / mean) : 1.0f;
        for (int e = 0; e < N_EXPERTS; e++) ctx.gsp[l][e] *= inv;
    }

    static float rcr[N_LAYERS][N_EXPERTS];
    for (int l = 0; l < N_LAYERS; l++)
        for (int e = 0; e < N_EXPERTS; e++)
            rcr[l][e] = 1.0f;
    uint32_t flags = 0u;
    if (load_rcr_from_dense(argv[2], rcr)) {
        flags |= 1u;
        printf("[ACE] Loaded RCR router norms from %s\n", argv[2]);
    } else {
        printf("[ACE] Using uniform RCR=1.0 (dense=%s)\n", argv[2]);
    }

    uint8_t ohdr[ACE_HDR_BYTES];
    memset(ohdr, 0, sizeof(ohdr));
    memcpy(ohdr, ACE_MAGIC, 8);
    uint32_t u[4] = { 1u, N_LAYERS, N_EXPERTS, flags };
    memcpy(ohdr + 8, u, sizeof(u));

    FILE *fo = fopen(argv[3], "wb");
    if (!fo) { perror("fopen out"); return 4; }
    fwrite(ohdr, 1, sizeof(ohdr), fo);
    fwrite(ctx.gsp, sizeof(float), N_LAYERS * N_EXPERTS, fo);
    fwrite(rcr, sizeof(float), N_LAYERS * N_EXPERTS, fo);
    fclose(fo);
    printf("DONE: %s (%zu B, flags=0x%x)\n", argv[3], (size_t)ACE_HDR_BYTES + 2u * N_LAYERS * N_EXPERTS * sizeof(float), flags);
    return 0;
}
