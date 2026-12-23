#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "qwen4_q3_g64.h"

/*
 * Fast Q4_g64 -> Linear Planar Q3_g64 MSE converter.
 * Uses 5-point MSE grid over {1.00, 0.94, 0.88, 0.82, 0.76} range shrink.
 *
 * Usage:
 *   Single expert slab: pack_q3_from_q4 --single <q4_slab.bin> <q3_slab.bin>
 *   Full experts file : pack_q3_from_q4 <qwen4_experts.bin> <qwen4_experts_q3.bin> [nthreads=6]
 */

#define Q4_PROJ_W_BYTES  524288u
#define Q4_PROJ_S_BYTES  32768u
#define Q4_PROJ_B_BYTES  32768u
#define Q4_PROJ_BYTES    589824u
#define Q4_SLAB_BYTES    1769472u
#define Q4_N_LAYERS      40u
#define Q4_N_EXPERTS     256u
#define Q4_TOTAL_EXPERTS (Q4_N_LAYERS * Q4_N_EXPERTS)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Quantize one 64-weight group using 5-point MSE shrink grid -> q[64] in 0..7, BF16 (s, b) */
static void quant_g64_mse(const float w[64], uint8_t q_out[64], uint16_t *s_out, uint16_t *b_out) {
    static const float GRID[5] = { 1.00f, 0.94f, 0.88f, 0.82f, 0.76f };
    float wmin = w[0], wmax = w[0];
    for (int i = 1; i < 64; i++) {
        if (w[i] < wmin) wmin = w[i];
        if (w[i] > wmax) wmax = w[i];
    }
    const float span = wmax - wmin;
    if (!(span > 1e-12f)) {
        memset(q_out, 0, 64);
        *s_out = 0;
        *b_out = q4_q3_f32_to_bf16(wmin);
        return;
    }
    const float mid = 0.5f * (wmin + wmax);
    float best_err = 1e30f;
    uint16_t best_s = 0, best_b = 0;
    uint8_t best_q[64];

    for (int gi = 0; gi < 5; gi++) {
        const float half = 0.5f * span * GRID[gi];
        const float lo = mid - half;
        const float sc = (2.0f * half) * (1.0f / 7.0f);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint16_t s_bf = q4_q3_f32_to_bf16(sc);
        const uint16_t b_bf = q4_q3_f32_to_bf16(lo);
        const float sf = q4_q3_bf16_to_f32(s_bf);
        const float bf = q4_q3_bf16_to_f32(b_bf);

        float err = 0.0f;
        uint8_t qt[64];
        for (int i = 0; i < 64; i++) {
            int qi = (int)lrintf((w[i] - lo) * inv);
            if (qi < 0) qi = 0; else if (qi > 7) qi = 7;
            qt[i] = (uint8_t)qi;
            float d = (sf * (float)qi + bf) - w[i];
            err += d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_s = s_bf;
            best_b = b_bf;
            memcpy(best_q, qt, 64);
        }
    }
    memcpy(q_out, best_q, 64);
    *s_out = best_s;
    *b_out = best_b;
}

/* Convert one projection from Q4_g64 (589,824 B) to Q3_g64 planar (458,752 B) */
static void convert_proj(const uint8_t *q4_proj, uint8_t *q3_proj, int M, int K) {
    const uint8_t  *q4_w = q4_proj;
    const uint16_t *q4_s = (const uint16_t *)(q4_proj + Q4_PROJ_W_BYTES);
    const uint16_t *q4_b = (const uint16_t *)(q4_proj + Q4_PROJ_W_BYTES + Q4_PROJ_S_BYTES);

    uint8_t  *q3_l2 = q3_proj;
    uint8_t  *q3_h1 = q3_proj + Q4_Q3_PROJ_W2;
    uint16_t *q3_s  = (uint16_t *)(q3_proj + Q4_Q3_PROJ_W2 + Q4_Q3_PROJ_W1);
    uint16_t *q3_b  = (uint16_t *)(q3_proj + Q4_Q3_PROJ_W2 + Q4_Q3_PROJ_W1 + Q4_Q3_PROJ_S);

    memset(q3_l2, 0, Q4_Q3_PROJ_W2);
    memset(q3_h1, 0, Q4_Q3_PROJ_W1);

    const int ng = K >> 6;
    float wbuf[64];
    uint8_t qbuf[2048]; /* row of quantized 0..7 values */

    for (int r = 0; r < M; r++) {
        const uint8_t *wr = q4_w + (size_t)r * (size_t)(K >> 1);
        for (int g = 0; g < ng; g++) {
            const float sc = q4_q3_bf16_to_f32(q4_s[(size_t)r * (size_t)ng + (size_t)g]);
            const float bi = q4_q3_bf16_to_f32(q4_b[(size_t)r * (size_t)ng + (size_t)g]);
            const uint8_t *wg = wr + g * 32;
            for (int i = 0; i < 32; i++) {
                uint8_t byte = wg[i];
                wbuf[2 * i + 0] = sc * (float)(byte & 0x0Fu) + bi;
                wbuf[2 * i + 1] = sc * (float)(byte >> 4)    + bi;
            }
            uint16_t sb, bb;
            quant_g64_mse(wbuf, qbuf + g * 64, &sb, &bb);
            q3_s[(size_t)r * (size_t)ng + (size_t)g] = sb;
            q3_b[(size_t)r * (size_t)ng + (size_t)g] = bb;
        }

        /* Pack qbuf[0..K-1] into planar deinterleaved w_lo2 / w_hi1 */
        if (K == 2048) {
            uint8_t *rl2 = q3_l2 + (size_t)r * 512u;
            uint8_t *rh1 = q3_h1 + (size_t)r * 256u;
            for (int j = 0; j < 4; j++) {
                const uint8_t *c0 = qbuf + (j * 2 + 0) * 256;
                const uint8_t *c1 = qbuf + (j * 2 + 1) * 256;
                uint8_t *dst = rl2 + j * 128;
                for (int b = 0; b < 128; b++) {
                    dst[b] = (uint8_t)(
                        (c0[2 * b + 0] & 3u) |
                        ((c0[2 * b + 1] & 3u) << 2) |
                        ((c1[2 * b + 0] & 3u) << 4) |
                        ((c1[2 * b + 1] & 3u) << 6));
                }
            }
            for (int h = 0; h < 2; h++) {
                const uint8_t *c0 = qbuf + (h * 4 + 0) * 256;
                const uint8_t *c1 = qbuf + (h * 4 + 1) * 256;
                const uint8_t *c2 = qbuf + (h * 4 + 2) * 256;
                const uint8_t *c3 = qbuf + (h * 4 + 3) * 256;
                uint8_t *dst = rh1 + h * 128;
                for (int b = 0; b < 128; b++) {
                    dst[b] = (uint8_t)(
                        (((c0[2 * b + 0] >> 2) & 1u) << 0) |
                        (((c0[2 * b + 1] >> 2) & 1u) << 1) |
                        (((c1[2 * b + 0] >> 2) & 1u) << 2) |
                        (((c1[2 * b + 1] >> 2) & 1u) << 3) |
                        (((c2[2 * b + 0] >> 2) & 1u) << 4) |
                        (((c2[2 * b + 1] >> 2) & 1u) << 5) |
                        (((c3[2 * b + 0] >> 2) & 1u) << 6) |
                        (((c3[2 * b + 1] >> 2) & 1u) << 7));
                }
            }
        } else {
            /* K == 512 (down) */
            const uint8_t *c0 = qbuf;
            const uint8_t *c1 = qbuf + 256;
            uint8_t *rl2 = q3_l2 + (size_t)r * 128u;
            uint8_t *rh1 = q3_h1 + (size_t)(r >> 1) * 128u;
            const int rp = (r & 1) * 4;
            for (int b = 0; b < 128; b++) {
                rl2[b] = (uint8_t)(
                    (c0[2 * b + 0] & 3u) |
                    ((c0[2 * b + 1] & 3u) << 2) |
                    ((c1[2 * b + 0] & 3u) << 4) |
                    ((c1[2 * b + 1] & 3u) << 6));
                rh1[b] |= (uint8_t)((
                    (((c0[2 * b + 0] >> 2) & 1u) << 0) |
                    (((c0[2 * b + 1] >> 2) & 1u) << 1) |
                    (((c1[2 * b + 0] >> 2) & 1u) << 2) |
                    (((c1[2 * b + 1] >> 2) & 1u) << 3)) << rp);
            }
        }
    }
}

static void convert_slab(const uint8_t *q4_slab, uint8_t *q3_slab) {
    convert_proj(q4_slab + 0u * Q4_PROJ_BYTES, q3_slab + 0u * Q4_Q3_PROJ_BYTES, 512, 2048);
    convert_proj(q4_slab + 1u * Q4_PROJ_BYTES, q3_slab + 1u * Q4_Q3_PROJ_BYTES, 512, 2048);
    convert_proj(q4_slab + 2u * Q4_PROJ_BYTES, q3_slab + 2u * Q4_Q3_PROJ_BYTES, 2048, 512);
}

static int pread_all(int fd, void *buf, size_t n, off_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, off + (off_t)got);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int pwrite_all(int fd, const void *buf, size_t n, off_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t put = 0;
    while (put < n) {
        ssize_t w = pwrite(fd, p + put, n - put, off + (off_t)put);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        put += (size_t)w;
    }
    return 0;
}

typedef struct {
    int in_fd;
    int out_fd;
    _Atomic uint32_t next_idx;
    _Atomic uint32_t done_cnt;
    int err;
} work_ctx_t;

static void *worker_fn(void *arg) {
    work_ctx_t *ctx = (work_ctx_t *)arg;
    uint8_t *q4_buf = (uint8_t *)malloc(Q4_SLAB_BYTES);
    uint8_t *q3_buf = (uint8_t *)malloc(Q4_Q3_SLAB_BYTES);
    if (!q4_buf || !q3_buf) {
        ctx->err = 1;
        free(q4_buf); free(q3_buf);
        return NULL;
    }
    for (;;) {
        uint32_t idx = ctx->next_idx++;
        if (idx >= Q4_TOTAL_EXPERTS) break;
        off_t in_off = (off_t)idx * (off_t)Q4_SLAB_BYTES;
        off_t out_off = (off_t)Q4_Q3_HDR_BYTES + (off_t)idx * (off_t)Q4_Q3_SLAB_BYTES;
        if (pread_all(ctx->in_fd, q4_buf, Q4_SLAB_BYTES, in_off) != 0) {
            ctx->err = 2;
            break;
        }
        convert_slab(q4_buf, q3_buf);
        if (pwrite_all(ctx->out_fd, q3_buf, Q4_Q3_SLAB_BYTES, out_off) != 0) {
            ctx->err = 3;
            break;
        }
        uint32_t d = ++ctx->done_cnt;
        if ((d & 511u) == 0u || d == Q4_TOTAL_EXPERTS) {
            fprintf(stderr, "[pack_q3] %u / %u (%.1f%%)\n",
                    d, Q4_TOTAL_EXPERTS, 100.0 * (double)d / (double)Q4_TOTAL_EXPERTS);
            fflush(stderr);
        }
    }
    free(q4_buf);
    free(q3_buf);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc >= 4 && strcmp(argv[1], "--single") == 0) {
        int in_fd = open(argv[2], O_RDONLY);
        if (in_fd < 0) { perror(argv[2]); return 1; }
        uint8_t *q4_buf = (uint8_t *)malloc(Q4_SLAB_BYTES);
        uint8_t *q3_buf = (uint8_t *)malloc(Q4_Q3_SLAB_BYTES);
        if (pread_all(in_fd, q4_buf, Q4_SLAB_BYTES, 0) != 0) {
            fprintf(stderr, "short read %s\n", argv[2]);
            return 1;
        }
        close(in_fd);
        double t0 = now_s();
        convert_slab(q4_buf, q3_buf);
        double dt = (now_s() - t0) * 1000.0;
        int out_fd = open(argv[3], O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (out_fd < 0) { perror(argv[3]); return 1; }
        if (pwrite_all(out_fd, q3_buf, Q4_Q3_SLAB_BYTES, 0) != 0) {
            perror("write");
            return 1;
        }
        close(out_fd);
        printf("Converted single slab -> %s (%u B) in %.2f ms\n", argv[3], Q4_Q3_SLAB_BYTES, dt);
        free(q4_buf); free(q3_buf);
        return 0;
    }

    if (argc < 3) {
        fprintf(stderr, "Usage: %s [--single] <in_q4> <out_q3> [nthreads=6]\n", argv[0]);
        return 1;
    }
    int nthreads = (argc >= 4) ? atoi(argv[3]) : 6;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 16) nthreads = 16;

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) { perror(argv[1]); return 1; }
    int out_fd = open(argv[2], O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) { perror(argv[2]); close(in_fd); return 1; }

    uint8_t hdr[Q4_Q3_HDR_BYTES];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, Q4_Q3_MAGIC, 8);
    uint32_t meta[6] = { 1u, Q4_N_LAYERS, Q4_N_EXPERTS, Q4_Q3_SLAB_BYTES, Q4_Q3_PROJ_BYTES, 64u };
    memcpy(hdr + 8, meta, sizeof(meta));
    if (pwrite_all(out_fd, hdr, sizeof(hdr), 0) != 0) {
        perror("write hdr");
        return 1;
    }

    work_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.in_fd = in_fd;
    ctx.out_fd = out_fd;

    double t0 = now_s();
    pthread_t th[16];
    for (int i = 0; i < nthreads; i++) {
        pthread_create(&th[i], NULL, worker_fn, &ctx);
    }
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
    }
    fsync(out_fd);
    close(out_fd);
    close(in_fd);

    double dt = now_s() - t0;
    if (ctx.err) {
        fprintf(stderr, "FAILED with err=%d\n", ctx.err);
        return 1;
    }
    uint64_t expected_sz = (uint64_t)Q4_Q3_HDR_BYTES + (uint64_t)Q4_TOTAL_EXPERTS * (uint64_t)Q4_Q3_SLAB_BYTES;
    printf("Done: %u experts -> %s (%llu B) in %.1f s (%.1f exp/s)\n",
           Q4_TOTAL_EXPERTS, argv[2], (unsigned long long)expected_sz, dt, (double)Q4_TOTAL_EXPERTS / dt);
    return 0;
}
