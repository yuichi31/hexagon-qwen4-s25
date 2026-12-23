#ifndef QWEN4_CSV_DECODE_H
#define QWEN4_CSV_DECODE_H

/*
 * Certified Top-k Output Layer (CSV-Decode, Rev 4.0 Sec 4.3).
 *
 * Uses Cauchy-Schwarz upper bounds over offline K-means clusters of dequantized
 * Q4_0 lm_head rows:
 *     U_c = <mu_c, h_t> + (R_c + eps_acc) * ||h_t||_2
 * Clusters are visited in descending U_c order and terminated as soon as
 * U_c < current_topk_min, guaranteeing 100% BIT-EXACT top_k (k = 20).
 *
 * Self-contained and host-testable via a pluggable row-dot callback.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Q4_CSV_MAGIC "Q4CSVD01"
#define Q4_CSV_TOPK  20

typedef struct {
    int32_t id;
    float   val;
} q4_csv_ent_t;

typedef struct {
    int32_t  vocab_n;
    int32_t  dim;
    int32_t  n_clusters;
    float    eps_acc;
    uint32_t *offsets;   /* [n_clusters + 1] */
    uint32_t *token_ids; /* [vocab_n] */
    float    *centroids; /* [n_clusters * dim] */
    float    *radii;     /* [n_clusters] */
} q4_csv_ctx_t;

typedef float (*q4_csv_row_dot_fn)(void *user_ctx, int32_t token_id, const float *h, int dim);

typedef struct {
    int32_t cluster_id;
    float   upper_bound;
} q4_csv_cbound_t;

static int q4_csv_cmp_bound_desc(const void *a, const void *b) {
    float ua = ((const q4_csv_cbound_t *)a)->upper_bound;
    float ub = ((const q4_csv_cbound_t *)b)->upper_bound;
    return (ua < ub) - (ua > ub);
}

static inline void q4_csv_free(q4_csv_ctx_t *ctx) {
    free(ctx->offsets);
    free(ctx->token_ids);
    free(ctx->centroids);
    free(ctx->radii);
    memset(ctx, 0, sizeof(*ctx));
}

static inline int q4_csv_load(q4_csv_ctx_t *ctx, const char *path) {
    memset(ctx, 0, sizeof(*ctx));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[8];
    uint32_t hdr[8]; /* V, D, C, eps_bits, off_offsets, off_tids, off_cent, off_rad */
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, Q4_CSV_MAGIC, 8) != 0 ||
        fread(hdr, 4, 8, f) != 8) {
        fclose(f);
        return -2;
    }
    ctx->vocab_n = (int32_t)hdr[0];
    ctx->dim = (int32_t)hdr[1];
    ctx->n_clusters = (int32_t)hdr[2];
    memcpy(&ctx->eps_acc, &hdr[3], sizeof(float));

    ctx->offsets   = (uint32_t *)malloc((size_t)(ctx->n_clusters + 1) * sizeof(uint32_t));
    ctx->token_ids = (uint32_t *)malloc((size_t)ctx->vocab_n * sizeof(uint32_t));
    ctx->centroids = (float *)malloc((size_t)ctx->n_clusters * (size_t)ctx->dim * sizeof(float));
    ctx->radii     = (float *)malloc((size_t)ctx->n_clusters * sizeof(float));
    if (!ctx->offsets || !ctx->token_ids || !ctx->centroids || !ctx->radii) {
        fclose(f);
        q4_csv_free(ctx);
        return -3;
    }

    int ok = 1;
    if (fseek(f, (long)hdr[4], SEEK_SET) != 0 ||
        fread(ctx->offsets, sizeof(uint32_t), (size_t)(ctx->n_clusters + 1), f) != (size_t)(ctx->n_clusters + 1)) ok = 0;
    if (ok && (fseek(f, (long)hdr[5], SEEK_SET) != 0 ||
        fread(ctx->token_ids, sizeof(uint32_t), (size_t)ctx->vocab_n, f) != (size_t)ctx->vocab_n)) ok = 0;
    if (ok && (fseek(f, (long)hdr[6], SEEK_SET) != 0 ||
        fread(ctx->centroids, sizeof(float), (size_t)ctx->n_clusters * (size_t)ctx->dim, f) != (size_t)ctx->n_clusters * (size_t)ctx->dim)) ok = 0;
    if (ok && (fseek(f, (long)hdr[7], SEEK_SET) != 0 ||
        fread(ctx->radii, sizeof(float), (size_t)ctx->n_clusters, f) != (size_t)ctx->n_clusters)) ok = 0;

    fclose(f);
    if (!ok) { q4_csv_free(ctx); return -4; }
    return 0;
}

/* Compute exact certified top_k tokens using Cauchy-Schwarz cluster pruning.
 * Returns number of exact rows evaluated (out_eval_count) for telemetry. */
static inline int q4_csv_topk_certified(
    const q4_csv_ctx_t *ctx,
    const float *h,
    int k,
    q4_csv_row_dot_fn row_dot,
    void *user_ctx,
    q4_csv_ent_t *out_top,
    int *out_eval_count
) {
    if (k < 1) k = 1;
    if (k > ctx->vocab_n) k = ctx->vocab_n;

    double h2 = 0.0;
    for (int d = 0; d < ctx->dim; d++) h2 += (double)h[d] * (double)h[d];
    float h_norm = (float)sqrt(h2);

    q4_csv_cbound_t *bounds = (q4_csv_cbound_t *)malloc((size_t)ctx->n_clusters * sizeof(q4_csv_cbound_t));
    if (!bounds) return -1;

    for (int c = 0; c < ctx->n_clusters; c++) {
        const float *mu = ctx->centroids + (size_t)c * (size_t)ctx->dim;
        double dot = 0.0;
        for (int d = 0; d < ctx->dim; d++) dot += (double)mu[d] * (double)h[d];
        bounds[c].cluster_id = c;
        bounds[c].upper_bound = (float)dot + (ctx->radii[c] + ctx->eps_acc) * h_norm;
    }
    qsort(bounds, (size_t)ctx->n_clusters, sizeof(q4_csv_cbound_t), q4_csv_cmp_bound_desc);

    int filled = 0;
    int min_idx = 0;
    float min_val = -1e30f;
    int evaluated = 0;

    for (int ci = 0; ci < ctx->n_clusters; ci++) {
        if (filled == k && bounds[ci].upper_bound < min_val) {
            break; /* Certified termination: no remaining cluster can beat top-k min! */
        }
        int c = bounds[ci].cluster_id;
        uint32_t s0 = ctx->offsets[c];
        uint32_t s1 = ctx->offsets[c + 1];
        for (uint32_t p = s0; p < s1; p++) {
            int32_t tid = (int32_t)ctx->token_ids[p];
            float v = row_dot(user_ctx, tid, h, ctx->dim);
            evaluated++;
            if (filled < k) {
                out_top[filled].id = tid;
                out_top[filled].val = v;
                filled++;
                if (filled == k) {
                    min_idx = 0;
                    min_val = out_top[0].val;
                    for (int j = 1; j < k; j++) {
                        if (out_top[j].val < min_val) { min_val = out_top[j].val; min_idx = j; }
                    }
                }
            } else if (v > min_val) {
                out_top[min_idx].id = tid;
                out_top[min_idx].val = v;
                min_idx = 0;
                min_val = out_top[0].val;
                for (int j = 1; j < k; j++) {
                    if (out_top[j].val < min_val) { min_val = out_top[j].val; min_idx = j; }
                }
            }
        }
    }

    /* Insertion sort descending */
    for (int i = 1; i < filled; i++) {
        q4_csv_ent_t key = out_top[i];
        int j = i - 1;
        while (j >= 0 && out_top[j].val < key.val) {
            out_top[j + 1] = out_top[j];
            j--;
        }
        out_top[j + 1] = key;
    }

    free(bounds);
    if (out_eval_count) *out_eval_count = evaluated;
    return filled;
}

#endif /* QWEN4_CSV_DECODE_H */
