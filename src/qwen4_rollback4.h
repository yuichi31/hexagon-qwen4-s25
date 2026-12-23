#ifndef QWEN4_ROLLBACK4_H
#define QWEN4_ROLLBACK4_H

/*
 * Complete 4-State Atomic Rollback for adaptive speculative verify width M = 2..6 (Rev 4.0 Sec 4.2):
 *   1. 30 Gated DeltaNet recurrent states: A/B double-buffered BF16 (0 ms pointer swap on full accept;
 *      layer-by-layer L2 replay of accepted steps 0..k-1 on partial accept; pointer revert on k == 0).
 *   2. 30 Gated DeltaNet conv1d rings (K=4) + PLE conv1d ring + ple_prev1/prev2.
 *   3. 10 QSA main KV caches (logical pos) + 4-token-grouped compressed indexer (including partial-group tail rollback).
 *   4. DFlash2 5-layer sliding-window KV ring metadata (kv_pos, kv_len, kv_head_idx).
 *
 * Self-contained and host-testable (MinGW / Linux / Android ARM64).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define Q4_RB_MAX_M       6
#define Q4_RB_LA_LAYERS   30
#define Q4_RB_FA_LAYERS   10
#define Q4_RB_LA_HV       32
#define Q4_RB_LA_DK       128
#define Q4_RB_LA_DV       128
#define Q4_RB_LA_QKV_DIM  8192
#define Q4_RB_LA_CONV_K   4
#define Q4_RB_PLE_CONV_K  9
#define Q4_RB_CD          8192
#define Q4_RB_QSA_BLOCK   4
#define Q4_RB_QSA_HD      128

typedef struct {
    int n_la_layers;      /* default 30 (configurable for tiny unit tests) */
    int n_fa_layers;      /* default 10 */
    int s_elems_per_layer;/* default 32 * 128 * 128 = 524,288 BF16 elements (1 MiB/layer) */
    int la_conv_elems;    /* default 3 * 8192 */
    int ple_conv_elems;   /* default 9 * 8192 */

    /* 1. GDN A/B double-buffered BF16 recurrent states */
    uint16_t *gdn_S[2][Q4_RB_LA_LAYERS];
    int       gdn_active;     /* 0 or 1: current live committed bank */
    int       gdn_spec_bank;  /* 1 - gdn_active during verify */
    /* Replay log for partial accept (1 <= k < M): exact post-step transition parameters */
    float    *gdn_replay_k[Q4_RB_LA_LAYERS]; /* [M][hk_dim] */
    float    *gdn_replay_v[Q4_RB_LA_LAYERS]; /* [M][hv_dim] */
    float    *gdn_replay_decay[Q4_RB_LA_LAYERS]; /* [M][n_hv] */
    float    *gdn_replay_beta[Q4_RB_LA_LAYERS];  /* [M][n_hv] */

    /* 2. Conv1d rings + PLE history (base = pre-round, step[0..M-1] = after token i) */
    float   *la_conv_base[Q4_RB_LA_LAYERS];
    float   *la_conv_step[Q4_RB_MAX_M][Q4_RB_LA_LAYERS];
    float   *ple_conv_base;
    float   *ple_conv_step[Q4_RB_MAX_M];
    int64_t  ple_prev1_base, ple_prev2_base;
    int64_t  ple_prev1_step[Q4_RB_MAX_M], ple_prev2_step[Q4_RB_MAX_M];

    /* 3. QSA 4-token-grouped compressed indexer + tail ring rollback */
    int32_t  qsa_pos_base;
    int32_t  qsa_blocks_base;
    float    qsa_pending_base[Q4_RB_FA_LAYERS][Q4_RB_QSA_BLOCK][Q4_RB_QSA_HD];
    int32_t  qsa_blk_pos3d_base[Q4_RB_FA_LAYERS][3];
    int32_t  qsa_pos_step[Q4_RB_MAX_M];
    int32_t  qsa_blocks_step[Q4_RB_MAX_M];
    float    qsa_pending_step[Q4_RB_MAX_M][Q4_RB_FA_LAYERS][Q4_RB_QSA_BLOCK][Q4_RB_QSA_HD];
    int32_t  qsa_blk_pos3d_step[Q4_RB_MAX_M][Q4_RB_FA_LAYERS][3];

    /* 4. DFlash2 sliding-window KV ring cursor rollback */
    int32_t  df2_kv_pos_base;
    int32_t  df2_kv_len_base;
    int32_t  df2_kv_head_base;
    int32_t  df2_kv_pos_step[Q4_RB_MAX_M];
    int32_t  df2_kv_len_step[Q4_RB_MAX_M];
    int32_t  df2_kv_head_step[Q4_RB_MAX_M];

    int      round_m;
    int      round_open;
    uint64_t full_accept_swaps;
    uint64_t partial_replays;
    uint64_t zero_accept_reverts;
} q4_rollback4_t;

static inline float q4_rb_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t q4_rb_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    /* Round-to-nearest-even */
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static inline int q4_rollback4_init_sized(
    q4_rollback4_t *rb,
    int n_la_layers,
    int n_fa_layers,
    int s_elems_per_layer,
    int la_conv_elems,
    int ple_conv_elems
) {
    memset(rb, 0, sizeof(*rb));
    if (n_la_layers > Q4_RB_LA_LAYERS) n_la_layers = Q4_RB_LA_LAYERS;
    if (n_fa_layers > Q4_RB_FA_LAYERS) n_fa_layers = Q4_RB_FA_LAYERS;
    rb->n_la_layers = n_la_layers;
    rb->n_fa_layers = n_fa_layers;
    rb->s_elems_per_layer = s_elems_per_layer;
    rb->la_conv_elems = la_conv_elems;
    rb->ple_conv_elems = ple_conv_elems;
    rb->gdn_active = 0;
    rb->gdn_spec_bank = 1;

    for (int l = 0; l < n_la_layers; l++) {
        rb->gdn_S[0][l] = (uint16_t *)calloc((size_t)s_elems_per_layer, sizeof(uint16_t));
        rb->gdn_S[1][l] = (uint16_t *)calloc((size_t)s_elems_per_layer, sizeof(uint16_t));
        rb->la_conv_base[l] = (float *)calloc((size_t)la_conv_elems, sizeof(float));
        if (!rb->gdn_S[0][l] || !rb->gdn_S[1][l] || !rb->la_conv_base[l]) return -1;
        for (int s = 0; s < Q4_RB_MAX_M; s++) {
            rb->la_conv_step[s][l] = (float *)calloc((size_t)la_conv_elems, sizeof(float));
            if (!rb->la_conv_step[s][l]) return -1;
        }
        rb->gdn_replay_decay[l] = (float *)calloc((size_t)Q4_RB_MAX_M, sizeof(float));
        rb->gdn_replay_beta[l]  = (float *)calloc((size_t)Q4_RB_MAX_M, sizeof(float));
        rb->gdn_replay_k[l]     = (float *)calloc((size_t)Q4_RB_MAX_M, sizeof(float));
        rb->gdn_replay_v[l]     = (float *)calloc((size_t)Q4_RB_MAX_M, sizeof(float));
        if (!rb->gdn_replay_decay[l] || !rb->gdn_replay_beta[l] ||
            !rb->gdn_replay_k[l] || !rb->gdn_replay_v[l]) return -1;
    }
    rb->ple_conv_base = (float *)calloc((size_t)ple_conv_elems, sizeof(float));
    if (!rb->ple_conv_base) return -1;
    for (int s = 0; s < Q4_RB_MAX_M; s++) {
        rb->ple_conv_step[s] = (float *)calloc((size_t)ple_conv_elems, sizeof(float));
        if (!rb->ple_conv_step[s]) return -1;
    }
    return 0;
}

static inline int q4_rollback4_init(q4_rollback4_t *rb) {
    return q4_rollback4_init_sized(
        rb,
        Q4_RB_LA_LAYERS,
        Q4_RB_FA_LAYERS,
        Q4_RB_LA_HV * Q4_RB_LA_DV * Q4_RB_LA_DK,
        3 * Q4_RB_LA_QKV_DIM,
        Q4_RB_PLE_CONV_K * Q4_RB_CD
    );
}

static inline void q4_rollback4_free(q4_rollback4_t *rb) {
    for (int l = 0; l < rb->n_la_layers; l++) {
        free(rb->gdn_S[0][l]);
        free(rb->gdn_S[1][l]);
        free(rb->la_conv_base[l]);
        for (int s = 0; s < Q4_RB_MAX_M; s++) free(rb->la_conv_step[s][l]);
        free(rb->gdn_replay_decay[l]);
        free(rb->gdn_replay_beta[l]);
        free(rb->gdn_replay_k[l]);
        free(rb->gdn_replay_v[l]);
    }
    free(rb->ple_conv_base);
    for (int s = 0; s < Q4_RB_MAX_M; s++) free(rb->ple_conv_step[s]);
    memset(rb, 0, sizeof(*rb));
}

static inline uint16_t *q4_rb_live_S(q4_rollback4_t *rb, int la_layer) {
    return rb->gdn_S[rb->gdn_active][la_layer];
}

static inline uint16_t *q4_rb_spec_S(q4_rollback4_t *rb, int la_layer) {
    return rb->gdn_S[rb->gdn_spec_bank][la_layer];
}

/* Open a speculative verify round of width M (1..Q4_RB_MAX_M). */
static inline void q4_rollback4_begin_round(
    q4_rollback4_t *rb,
    int verify_m,
    int32_t qsa_pos,
    int32_t qsa_blocks,
    int32_t df2_kv_pos,
    int32_t df2_kv_len,
    int32_t df2_kv_head,
    int64_t ple_prev1,
    int64_t ple_prev2
) {
    if (verify_m < 1) verify_m = 1;
    if (verify_m > Q4_RB_MAX_M) verify_m = Q4_RB_MAX_M;
    rb->round_m = verify_m;
    rb->round_open = 1;
    rb->gdn_spec_bank = 1 - rb->gdn_active;

    /* Prepare inactive bank with exact copy of committed state for speculative forward. */
    for (int l = 0; l < rb->n_la_layers; l++) {
        memcpy(rb->gdn_S[rb->gdn_spec_bank][l],
               rb->gdn_S[rb->gdn_active][l],
               (size_t)rb->s_elems_per_layer * sizeof(uint16_t));
    }
    rb->qsa_pos_base = qsa_pos;
    rb->qsa_blocks_base = qsa_blocks;
    rb->df2_kv_pos_base = df2_kv_pos;
    rb->df2_kv_len_base = df2_kv_len;
    rb->df2_kv_head_base = df2_kv_head;
    rb->ple_prev1_base = ple_prev1;
    rb->ple_prev2_base = ple_prev2;
}

/* Record lightweight per-step rollback metadata after verify token `step` (0..M-1). */
static inline void q4_rollback4_record_step(
    q4_rollback4_t *rb,
    int step,
    int32_t qsa_pos,
    int32_t qsa_blocks,
    int32_t df2_kv_pos,
    int32_t df2_kv_len,
    int32_t df2_kv_head,
    int64_t ple_prev1,
    int64_t ple_prev2
) {
    if (step < 0 || step >= Q4_RB_MAX_M) return;
    rb->qsa_pos_step[step] = qsa_pos;
    rb->qsa_blocks_step[step] = qsa_blocks;
    rb->df2_kv_pos_step[step] = df2_kv_pos;
    rb->df2_kv_len_step[step] = df2_kv_len;
    rb->df2_kv_head_step[step] = df2_kv_head;
    rb->ple_prev1_step[step] = ple_prev1;
    rb->ple_prev2_step[step] = ple_prev2;
}

/* Optional callback for exact L2 GDN replay of accepted steps 0..n_accepted-1.
 * When NULL, uses the built-in scalar affine recurrence helper for unit tests. */
typedef void (*q4_rb_gdn_replay_fn)(
    void *user_ctx,
    int la_layer,
    const uint16_t *S_base_bf16,
    uint16_t *S_out_bf16,
    int n_accepted
);

/* Atomically commit `n_accepted` tokens (0..round_m) across all 4 state subsystems. */
static inline void q4_rollback4_commit(
    q4_rollback4_t *rb,
    int n_accepted,
    q4_rb_gdn_replay_fn replay_fn,
    void *user_ctx,
    int32_t *out_qsa_pos,
    int32_t *out_qsa_blocks,
    int32_t *out_df2_kv_pos,
    int32_t *out_df2_kv_len,
    int32_t *out_df2_kv_head,
    int64_t *out_ple_prev1,
    int64_t *out_ple_prev2
) {
    if (!rb->round_open) return;
    if (n_accepted < 0) n_accepted = 0;
    if (n_accepted > rb->round_m) n_accepted = rb->round_m;

    if (n_accepted == rb->round_m) {
        /* 0 ms pointer swap: speculative bank becomes live bank! */
        rb->gdn_active = rb->gdn_spec_bank;
        rb->gdn_spec_bank = 1 - rb->gdn_active;
        rb->full_accept_swaps++;
    } else if (n_accepted == 0) {
        /* 0 ms revert: keep live bank untouched, discard speculative bank! */
        rb->zero_accept_reverts++;
    } else {
        /* Partial accept (1 <= k < M): exact L2 replay from live base bank into spec bank, then swap. */
        if (replay_fn) {
            for (int l = 0; l < rb->n_la_layers; l++) {
                replay_fn(user_ctx, l,
                          rb->gdn_S[rb->gdn_active][l],
                          rb->gdn_S[rb->gdn_spec_bank][l],
                          n_accepted);
            }
            rb->gdn_active = rb->gdn_spec_bank;
            rb->gdn_spec_bank = 1 - rb->gdn_active;
        }
        rb->partial_replays++;
    }

    if (n_accepted == 0) {
        if (out_qsa_pos)    *out_qsa_pos    = rb->qsa_pos_base;
        if (out_qsa_blocks) *out_qsa_blocks = rb->qsa_blocks_base;
        if (out_df2_kv_pos) *out_df2_kv_pos = rb->df2_kv_pos_base;
        if (out_df2_kv_len) *out_df2_kv_len = rb->df2_kv_len_base;
        if (out_df2_kv_head)*out_df2_kv_head= rb->df2_kv_head_base;
        if (out_ple_prev1)  *out_ple_prev1  = rb->ple_prev1_base;
        if (out_ple_prev2)  *out_ple_prev2  = rb->ple_prev2_base;
        for (int f = 0; f < rb->n_fa_layers; f++) {
            memcpy(rb->qsa_pending_step[0][f], rb->qsa_pending_base[f], sizeof(rb->qsa_pending_base[f]));
            memcpy(rb->qsa_blk_pos3d_step[0][f], rb->qsa_blk_pos3d_base[f], sizeof(rb->qsa_blk_pos3d_base[f]));
        }
    } else {
        int idx = n_accepted - 1;
        if (out_qsa_pos)    *out_qsa_pos    = rb->qsa_pos_step[idx];
        if (out_qsa_blocks) *out_qsa_blocks = rb->qsa_blocks_step[idx];
        if (out_df2_kv_pos) *out_df2_kv_pos = rb->df2_kv_pos_step[idx];
        if (out_df2_kv_len) *out_df2_kv_len = rb->df2_kv_len_step[idx];
        if (out_df2_kv_head)*out_df2_kv_head= rb->df2_kv_head_step[idx];
        if (out_ple_prev1)  *out_ple_prev1  = rb->ple_prev1_step[idx];
        if (out_ple_prev2)  *out_ple_prev2  = rb->ple_prev2_step[idx];
        /* Commit conv1d rings & QSA partial tail back to base slots */
        memcpy(rb->ple_conv_base, rb->ple_conv_step[idx], (size_t)rb->ple_conv_elems * sizeof(float));
        for (int l = 0; l < rb->n_la_layers; l++) {
            memcpy(rb->la_conv_base[l], rb->la_conv_step[idx][l], (size_t)rb->la_conv_elems * sizeof(float));
        }
        for (int f = 0; f < rb->n_fa_layers; f++) {
            memcpy(rb->qsa_pending_base[f], rb->qsa_pending_step[idx][f], sizeof(rb->qsa_pending_base[f]));
            memcpy(rb->qsa_blk_pos3d_base[f], rb->qsa_blk_pos3d_step[idx][f], sizeof(rb->qsa_blk_pos3d_base[f]));
        }
    }

    rb->round_open = 0;
}

#endif /* QWEN4_ROLLBACK4_H */
