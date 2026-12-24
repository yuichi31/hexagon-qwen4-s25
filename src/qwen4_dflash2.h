#ifndef QWEN4_DFLASH2_H
#define QWEN4_DFLASH2_H

/*
 * RadixArk/Qwen4-35B-A3B-Dflash2 Speculative Drafter (Phase 1 Production Runtime).
 *
 * Exact architecture verified against HF config.json, model.safetensors (81 BF16 tensors),
 * and SGLang commit c19e9c7d (dflash.py):
 *   - 5 causal GQA layers (hidden=2048, ffn=6144, 16 Q heads, 2 KV heads, head_dim=128)
 *   - Full Neox RoPE (theta=1e7), 1-centered RMSNorm (eps=1e-6, use_gemma_norm=false)
 *   - Sliding-window KV ring: 2,048 tokens (~10.0 MiB BF16)
 *   - Target auxiliary hidden-state taps: layers [19, 23, 27, 31, 35]
 *   - fc: [2048, 10240] (Q8_g64) -> hidden_norm (BF16)
 *   - DFlashGroupedConv: 2-tap dynamic depthwise causal conv (group_size=16, num_groups=128)
 *   - CandidateSelector: rank=256, top_k=16 bilinear transition scoring over target lm_head
 *   - Mask token ID: 248077 (<|MASK|>)
 *   - Native 1-branch sampled DFlash2 at T > 0.2 (100% lossless rejection sampling);
 *     greedy exact argmax match at T <= 0.2.
 *
 * Pure helpers compile standalone for host unit tests (tests/test_offline_suite.c).
 * Full engine-integrated runtime is guarded by #ifdef QWEN4_ENGINE_BUILD.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define Q4_DFLASH2_N_LAYERS    5
#define Q4_DFLASH2_HIDDEN      2048
#define Q4_DFLASH2_FFN         6144
#define Q4_DFLASH2_HQ          16
#define Q4_DFLASH2_HKV         2
#define Q4_DFLASH2_KV_DIM      (Q4_DFLASH2_HKV * 128) /* 256 */
#define Q4_DFLASH2_HD          128
#define Q4_DFLASH2_WINDOW      2048
#define Q4_DFLASH2_BLOCK_SIZE  8
#define Q4_DFLASH2_MASK_TOK    248077
#define Q4_DFLASH2_CONV_TAPS   2
#define Q4_DFLASH2_CONV_GSZ    16
#define Q4_DFLASH2_CONV_NG     (Q4_DFLASH2_HIDDEN / Q4_DFLASH2_CONV_GSZ) /* 128 */
#define Q4_DFLASH2_SEL_RANK    256
#define Q4_DFLASH2_SEL_TOPK    16
#define Q4_DFLASH2_N_TAPS      5
#define Q4_DFLASH2_ROPE_THETA  10000000.0
#define Q4_DFLASH2_EPS         1e-6f
#define Q4_DFLASH2_MAX_M       6

static const int Q4_DFLASH2_TAPS[Q4_DFLASH2_N_TAPS] = { 19, 23, 27, 31, 35 };

#ifndef QWEN4_ENGINE_BUILD
typedef struct {
    int      enabled;
    int      verify_m;
    int      kv_pos;
    int      kv_len;
    int      kv_head_idx;
    float    ema_accept;
    uint64_t rounds;
    uint64_t total_drafts;
    uint64_t total_accepted;
    float   *tap_buf;
    uint16_t *kv_k;
    uint16_t *kv_v;
} q4_dflash2_t;

static inline int q4_dflash2_init_runtime(q4_dflash2_t *df, int verify_m) {
    memset(df, 0, sizeof(*df));
    if (verify_m < 2) verify_m = 2;
    if (verify_m > Q4_DFLASH2_MAX_M) verify_m = Q4_DFLASH2_MAX_M;
    df->verify_m = verify_m;
    df->ema_accept = 0.72f;
    df->tap_buf = (float *)calloc((size_t)Q4_DFLASH2_N_TAPS * Q4_DFLASH2_HIDDEN, sizeof(float));
    size_t kv_elems = (size_t)Q4_DFLASH2_N_LAYERS * Q4_DFLASH2_HKV * Q4_DFLASH2_WINDOW * Q4_DFLASH2_HD;
    df->kv_k = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
    df->kv_v = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
    if (!df->tap_buf || !df->kv_k || !df->kv_v) {
        free(df->tap_buf); free(df->kv_k); free(df->kv_v);
        memset(df, 0, sizeof(*df));
        return -1;
    }
    df->enabled = 1;
    return 0;
}

static inline void q4_dflash2_free(q4_dflash2_t *df) {
    free(df->tap_buf);
    free(df->kv_k);
    free(df->kv_v);
    memset(df, 0, sizeof(*df));
}

static inline void q4_dflash2_reset(q4_dflash2_t *df) {
    if (!df->enabled) return;
    df->kv_pos = 0;
    df->kv_len = 0;
    df->kv_head_idx = 0;
    df->ema_accept = 0.72f;
    df->rounds = df->total_drafts = df->total_accepted = 0;
}

static inline void q4_dflash2_capture_tap(q4_dflash2_t *df, int layer_idx, const float *hidden_2048) {
    if (!df->enabled || !df->tap_buf || !hidden_2048) return;
    for (int t = 0; t < Q4_DFLASH2_N_TAPS; t++) {
        if (Q4_DFLASH2_TAPS[t] == layer_idx) {
            memcpy(df->tap_buf + (size_t)t * Q4_DFLASH2_HIDDEN,
                   hidden_2048,
                   (size_t)Q4_DFLASH2_HIDDEN * sizeof(float));
            return;
        }
    }
}
#endif /* !QWEN4_ENGINE_BUILD */

/* Adaptive verify width selector (Rev 4.0 Sec 4.1) */
static inline int q4_dflash2_choose_verify_m(int is_code, float ema_accept, int user_override_m) {
    if (user_override_m >= 2 && user_override_m <= Q4_DFLASH2_MAX_M) return user_override_m;
    if (!is_code) return 3;
    if (ema_accept >= 0.80f) return 6;
    if (ema_accept >= 0.65f) return 5;
    return 4;
}

/* CandidateSelector bilinear transition score:
 *   score(a -> b | h) = unary(b) + <pred_cb(a) * h_proj, succ_cb(b)> */
static inline float q4_dflash2_candidate_score(
    float unary_b,
    const float *pred_a,
    const float *h_proj,
    const float *succ_b,
    int rank
) {
    float dot = 0.0f;
    for (int r = 0; r < rank; r++) {
        dot += (pred_a[r] * h_proj[r]) * succ_b[r];
    }
    return unary_b + dot;
}

/* 100% lossless Leviathan/Chen rejection sampling for 1 drafted token. */
static inline int q4_dflash2_reject_sample(
    int draft_tok,
    const float *p_target,
    const float *q_draft,
    int vocab_n,
    float temperature,
    float u01_accept,
    float u01_resample,
    int *out_tok
) {
    if (temperature <= 0.2f) {
        int best = 0;
        float bv = p_target[0];
        for (int i = 1; i < vocab_n; i++) {
            if (p_target[i] > bv) { bv = p_target[i]; best = i; }
        }
        *out_tok = best;
        return (best == draft_tok) ? 1 : 0;
    }

    float p = p_target[draft_tok];
    float q = q_draft[draft_tok];
    float alpha = (q > 1e-12f) ? (p / q) : 1.0f;
    if (alpha > 1.0f) alpha = 1.0f;
    if (u01_accept < alpha) {
        *out_tok = draft_tok;
        return 1;
    }

    double sum_r = 0.0;
    for (int i = 0; i < vocab_n; i++) {
        float diff = p_target[i] - q_draft[i];
        if (diff > 0.0f) sum_r += (double)diff;
    }
    if (sum_r <= 1e-12) {
        *out_tok = draft_tok;
        return 1;
    }
    double target = (double)u01_resample * sum_r;
    double acc = 0.0;
    int chosen = vocab_n - 1;
    for (int i = 0; i < vocab_n; i++) {
        float diff = p_target[i] - q_draft[i];
        if (diff > 0.0f) {
            acc += (double)diff;
            if (acc >= target) { chosen = i; break; }
        }
    }
    *out_tok = chosen;
    return 0;
}

/* ============================================================================
 * Engine-Integrated DFlash2 Production Runtime (Android ARM64 / Linux / Mac)
 * ============================================================================ */
#ifdef QWEN4_ENGINE_BUILD

#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

typedef struct {
    char     name[96];
    uint64_t offset;
    uint64_t size;
    uint8_t *ptr;
} df2_ent_t;

typedef struct {
    const uint16_t *input_ln;      /* [2048] BF16 */
    const uint16_t *post_attn_ln;  /* [2048] BF16 */
    const uint16_t *q_norm;        /* [128]  BF16 */
    const uint16_t *k_norm;        /* [128]  BF16 */
    const uint16_t *attn_conv_base;/* [2, 2, 2048] BF16 */
    const uint16_t *mlp_conv_base; /* [2, 2, 2048] BF16 */
    qmat_t attn_conv_proj;         /* [512, 2048] Q8_g64 */
    qmat_t mlp_conv_proj;          /* [512, 2048] Q8_g64 */
    qmat_t q_proj;                 /* [2048, 2048] W4_g64 */
    qmat_t k_proj;                 /* [256, 2048]  W4_g64 */
    qmat_t v_proj;                 /* [256, 2048]  W4_g64 */
    qmat_t o_proj;                 /* [2048, 2048] W4_g64 */
    qmat_t gate_proj;              /* [6144, 2048] W4_g64 */
    qmat_t up_proj;                /* [6144, 2048] W4_g64 */
    qmat_t down_proj;              /* [2048, 6144] W4_g64 */
} df2_layer_t;

typedef struct {
    int enabled;
    int verify_m;
    int tap_mode; /* 0 = attn_hc x_in (SGLang attn_boundary.prepare), 1 = stream-avg H */
    int fd;
    df2_ent_t *ents;
    int n_ents;
    uint8_t *arena;
    size_t arena_bytes;

    qmat_t fc;                   /* [2048, 10240] Q8_g64 */
    const uint16_t *hidden_norm; /* [2048] BF16 */
    const uint16_t *final_norm;  /* [2048] BF16 */
    qmat_t sel_h_proj;           /* [256, 2048] Q8_g64 */
    qmat_t sel_pred_cb;          /* [248320, 256] W4_g64 (row-dequant only!) */
    qmat_t sel_succ_cb;          /* [248320, 256] W4_g64 (row-dequant only!) */
    df2_layer_t layers[Q4_DFLASH2_N_LAYERS];

    /* 5-layer 2048-token sliding-window BF16 KV ring: [L][HKV][WINDOW][HD] (~10.0 MiB) */
    uint16_t *kv_k;
    uint16_t *kv_v;
    int kv_pos;
    int kv_len;
    int kv_head_idx;
    float rope_inv_freq[Q4_DFLASH2_HD / 2];

    /* Preallocated scratch for B <= 6 */
    float *tap_buf;    /* [6 * 5 * 2048] */
    float *ctx_h;      /* [32 * 2048] */
    float *scr_h;      /* [8 * 2048] */
    float *scr_norm;   /* [8 * 2048] */
    float *scr_res;    /* [8 * 2048] */
    float *scr_sub;    /* [8 * 2048] */
    float *scr_conv_d; /* [8 * 512] */
    float *scr_q;      /* [8 * 2048] */
    float *scr_k;      /* [8 * 256] */
    float *scr_v;      /* [8 * 256] */
    float *scr_gate;   /* [8 * 6144] */
    float *scr_up;     /* [8 * 6144] */

    /* Rollback snapshots for target model (supports up to M=6 verify -> 5 drafts) */
    q4_mtp_snaps_t snaps;

    /* Stats */
    float    ema_accept;
    float    last_min_top1_prob;
    uint64_t rounds;
    uint64_t total_drafts;
    uint64_t total_accepted;
    double   draft_time_s;
    double   verify_time_s;
} q4_dflash2_t;

static inline uint8_t *df2_find(const q4_dflash2_t *df, const char *name) {
    for (int i = 0; i < df->n_ents; i++) {
        if (strcmp(df->ents[i].name, name) == 0) return df->ents[i].ptr;
    }
    return NULL;
}

static inline qmat_t df2_qmat(const q4_dflash2_t *df, const char *prefix, int out_dim, int in_dim, int bits) {
    qmat_t q;
    memset(&q, 0, sizeof(q));
    char nm[160];
    snprintf(nm, sizeof(nm), "%s.weight", prefix);
    q.w = (const uint32_t *)df2_find(df, nm);
    snprintf(nm, sizeof(nm), "%s.scales", prefix);
    q.s = (const uint16_t *)df2_find(df, nm);
    snprintf(nm, sizeof(nm), "%s.biases", prefix);
    q.b = (const uint16_t *)df2_find(df, nm);
    q.out_dim = out_dim;
    q.in_dim = in_dim;
    q.bits = bits;
    q.group_size = 64;
    return q;
}

static inline uint16_t df2_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static inline void df2_dequant_q4_row(const qmat_t *mat, int32_t row, float *out) {
    const int K = mat->in_dim;
    const int ng = K / 64;
    const uint8_t *wr = (const uint8_t *)mat->w + (size_t)row * (size_t)(K / 2);
    const uint16_t *sr = mat->s + (size_t)row * (size_t)ng;
    const uint16_t *br = mat->b + (size_t)row * (size_t)ng;
    for (int g = 0; g < ng; g++) {
        float sc = bf16_to_f32(sr[g]);
        float bi = bf16_to_f32(br[g]);
        const uint8_t *wg = wr + (size_t)g * 32u;
        for (int i = 0; i < 32; i++) {
            uint8_t byte = wg[i];
            out[g * 64 + 2 * i]     = (float)(byte & 0xf) * sc + bi;
            out[g * 64 + 2 * i + 1] = (float)(byte >> 4)  * sc + bi;
        }
    }
}

/* Parse minimal Q4DFL201 JSON entry list (name, offset, size) */
static int df2_parse_header(q4_dflash2_t *df, const char *path) {
    df->fd = open(path, O_RDONLY);
    if (df->fd < 0) return -1;
    uint8_t magic[8];
    uint64_t hlen = 0;
    if (read(df->fd, magic, 8) != 8 || memcmp(magic, "Q4DFL201", 8) != 0 ||
        read(df->fd, &hlen, 8) != 8 || hlen < 2 || hlen > (4ULL * 1024 * 1024)) {
        close(df->fd); df->fd = -1;
        return -2;
    }
    char *js = (char *)malloc((size_t)hlen + 1);
    if (!js || pread_full(df->fd, js, (size_t)hlen, 16) != 0) {
        free(js); close(df->fd); df->fd = -1;
        return -3;
    }
    js[hlen] = 0;

    int cap = 256;
    df->ents = (df2_ent_t *)calloc((size_t)cap, sizeof(df2_ent_t));
    df->n_ents = 0;

    const char *p = js;
    while ((p = strstr(p, "{\"name\":\"")) != NULL) {
        if (df->n_ents >= cap) {
            cap *= 2;
            df->ents = (df2_ent_t *)realloc(df->ents, (size_t)cap * sizeof(df2_ent_t));
        }
        df2_ent_t *e = &df->ents[df->n_ents];
        memset(e, 0, sizeof(*e));
        p += 9;
        const char *q = strchr(p, '"');
        if (!q) break;
        size_t nl = (size_t)(q - p);
        if (nl >= sizeof(e->name)) nl = sizeof(e->name) - 1;
        memcpy(e->name, p, nl);
        e->name[nl] = 0;

        const char *po = strstr(q, "\"offset\":");
        const char *ps = strstr(q, "\"size\":");
        if (!po || !ps) break;
        e->offset = strtoull(po + 9, NULL, 10);
        e->size   = strtoull(ps + 7, NULL, 10);
        df->n_ents++;
        p = ps + 7;
    }
    free(js);
    return (df->n_ents > 0) ? 0 : -4;
}

static void q4_dflash2_reset(q4_dflash2_t *df) {
    if (!df || !df->enabled) return;
    df->kv_pos = 0;
    df->kv_len = 0;
    df->kv_head_idx = 0;
    df->ema_accept = 0.72f;
    df->rounds = df->total_drafts = df->total_accepted = 0;
    df->draft_time_s = df->verify_time_s = 0.0;
}

static void q4_dflash2_free(q4_dflash2_t *df) {
    if (!df || !df->enabled) return;
    q4_mtp_snaps_free(&df->snaps);
    free(df->arena);
    free(df->ents);
    if (df->fd >= 0) close(df->fd);
    free(df->kv_k);
    free(df->kv_v);
    free(df->tap_buf);
    free(df->ctx_h);
    free(df->scr_h);
    free(df->scr_norm);
    free(df->scr_res);
    free(df->scr_sub);
    free(df->scr_conv_d);
    free(df->scr_q);
    free(df->scr_k);
    free(df->scr_v);
    free(df->scr_gate);
    free(df->scr_up);
    memset(df, 0, sizeof(*df));
}

static int q4_dflash2_load(q4_dflash2_t *df, q4_model_t *main_m, const char *dir, int verify_m) {
    memset(df, 0, sizeof(*df));
    df->fd = -1;
    char path[512];
    snprintf(path, sizeof(path), "%s/qwen4_dflash2.bin", dir);
    if (access(path, R_OK) != 0) return -1;
    if (df2_parse_header(df, path) != 0) return -2;

    size_t total = 0;
    for (int i = 0; i < df->n_ents; i++) total += (df->ents[i].size + 127ULL) & ~127ULL;
    df->arena_bytes = total + 256;
    if (posix_memalign((void **)&df->arena, 128, df->arena_bytes) != 0) {
        q4_dflash2_free(df);
        return -3;
    }
    size_t off = 0;
    for (int i = 0; i < df->n_ents; i++) {
        df2_ent_t *e = &df->ents[i];
        if (pread_full(df->fd, df->arena + off, e->size, (off_t)e->offset) != 0) {
            q4_dflash2_free(df);
            return -4;
        }
        e->ptr = df->arena + off;
        off += (e->size + 127ULL) & ~127ULL;
    }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(df->fd, 0, 0, POSIX_FADV_DONTNEED);
#endif

    df->fc          = df2_qmat(df, "fc", Q4_DFLASH2_HIDDEN, Q4_DFLASH2_N_TAPS * Q4_DFLASH2_HIDDEN, 8);
    df->hidden_norm = (const uint16_t *)df2_find(df, "hidden_norm.weight");
    df->final_norm  = (const uint16_t *)df2_find(df, "norm.weight");
    df->sel_h_proj  = df2_qmat(df, "candidate_selector.hidden_projection", Q4_DFLASH2_SEL_RANK, Q4_DFLASH2_HIDDEN, 8);
    df->sel_pred_cb = df2_qmat(df, "candidate_selector.predecessor_codebook", Q4_VOCAB, Q4_DFLASH2_SEL_RANK, 4);
    df->sel_succ_cb = df2_qmat(df, "candidate_selector.successor_codebook",   Q4_VOCAB, Q4_DFLASH2_SEL_RANK, 4);

    if (!df->fc.w || !df->hidden_norm || !df->final_norm || !df->sel_h_proj.w ||
        !df->sel_pred_cb.w || !df->sel_succ_cb.w) {
        fprintf(stderr, "[DFLASH2] Missing top-level tensors in %s\n", path);
        q4_dflash2_free(df);
        return -5;
    }

    for (int l = 0; l < Q4_DFLASH2_N_LAYERS; l++) {
        char p[96], q[160];
        snprintf(p, sizeof(p), "layers.%d", l);
        df2_layer_t *lw = &df->layers[l];
        snprintf(q, sizeof(q), "%s.input_layernorm.weight", p);         lw->input_ln = (const uint16_t *)df2_find(df, q);
        snprintf(q, sizeof(q), "%s.post_attention_layernorm.weight", p);lw->post_attn_ln = (const uint16_t *)df2_find(df, q);
        snprintf(q, sizeof(q), "%s.self_attn.q_norm.weight", p);        lw->q_norm = (const uint16_t *)df2_find(df, q);
        snprintf(q, sizeof(q), "%s.self_attn.k_norm.weight", p);        lw->k_norm = (const uint16_t *)df2_find(df, q);
        snprintf(q, sizeof(q), "%s.attention_conv.base_kernel", p);     lw->attn_conv_base = (const uint16_t *)df2_find(df, q);
        snprintf(q, sizeof(q), "%s.mlp_conv.base_kernel", p);           lw->mlp_conv_base = (const uint16_t *)df2_find(df, q);

        snprintf(q, sizeof(q), "%s.attention_conv.kernel_projection", p); lw->attn_conv_proj = df2_qmat(df, q, 512, Q4_DFLASH2_HIDDEN, 8);
        snprintf(q, sizeof(q), "%s.mlp_conv.kernel_projection", p);       lw->mlp_conv_proj  = df2_qmat(df, q, 512, Q4_DFLASH2_HIDDEN, 8);
        snprintf(q, sizeof(q), "%s.self_attn.q_proj", p); lw->q_proj = df2_qmat(df, q, Q4_DFLASH2_HIDDEN, Q4_DFLASH2_HIDDEN, 4);
        snprintf(q, sizeof(q), "%s.self_attn.k_proj", p); lw->k_proj = df2_qmat(df, q, Q4_DFLASH2_KV_DIM, Q4_DFLASH2_HIDDEN, 4);
        snprintf(q, sizeof(q), "%s.self_attn.v_proj", p); lw->v_proj = df2_qmat(df, q, Q4_DFLASH2_KV_DIM, Q4_DFLASH2_HIDDEN, 4);
        snprintf(q, sizeof(q), "%s.self_attn.o_proj", p); lw->o_proj = df2_qmat(df, q, Q4_DFLASH2_HIDDEN, Q4_DFLASH2_HIDDEN, 4);
        snprintf(q, sizeof(q), "%s.mlp.gate_proj", p);    lw->gate_proj = df2_qmat(df, q, Q4_DFLASH2_FFN, Q4_DFLASH2_HIDDEN, 4);
        snprintf(q, sizeof(q), "%s.mlp.up_proj", p);      lw->up_proj   = df2_qmat(df, q, Q4_DFLASH2_FFN, Q4_DFLASH2_HIDDEN, 4);
        snprintf(q, sizeof(q), "%s.mlp.down_proj", p);    lw->down_proj = df2_qmat(df, q, Q4_DFLASH2_HIDDEN, Q4_DFLASH2_FFN, 4);
        if (!lw->input_ln || !lw->q_proj.w || !lw->gate_proj.w || !lw->attn_conv_base) {
            fprintf(stderr, "[DFLASH2] Missing layer %d tensors in %s\n", l, path);
            q4_dflash2_free(df);
            return -6;
        }
    }

    size_t kv_elems = (size_t)Q4_DFLASH2_N_LAYERS * Q4_DFLASH2_HKV * Q4_DFLASH2_WINDOW * Q4_DFLASH2_HD;
    df->kv_k = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
    df->kv_v = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
    df->tap_buf    = (float *)calloc((size_t)Q4_DFLASH2_MAX_M * Q4_DFLASH2_N_TAPS * Q4_DFLASH2_HIDDEN, sizeof(float));
    df->ctx_h      = (float *)calloc((size_t)32 * Q4_DFLASH2_HIDDEN, sizeof(float));
    df->scr_h      = (float *)calloc((size_t)8 * Q4_DFLASH2_HIDDEN, sizeof(float));
    df->scr_norm   = (float *)calloc((size_t)8 * Q4_DFLASH2_HIDDEN, sizeof(float));
    df->scr_res    = (float *)calloc((size_t)8 * Q4_DFLASH2_HIDDEN, sizeof(float));
    df->scr_sub    = (float *)calloc((size_t)8 * Q4_DFLASH2_HIDDEN, sizeof(float));
    df->scr_conv_d = (float *)calloc((size_t)8 * 512, sizeof(float));
    df->scr_q      = (float *)calloc((size_t)8 * Q4_DFLASH2_HIDDEN, sizeof(float));
    df->scr_k      = (float *)calloc((size_t)8 * Q4_DFLASH2_KV_DIM, sizeof(float));
    df->scr_v      = (float *)calloc((size_t)8 * Q4_DFLASH2_KV_DIM, sizeof(float));
    df->scr_gate   = (float *)calloc((size_t)8 * Q4_DFLASH2_FFN, sizeof(float));
    df->scr_up     = (float *)calloc((size_t)8 * Q4_DFLASH2_FFN, sizeof(float));

    for (int j = 0; j < Q4_DFLASH2_HD / 2; j++) {
        df->rope_inv_freq[j] = (float)(1.0 / pow(Q4_DFLASH2_ROPE_THETA, (2.0 * j) / (double)Q4_DFLASH2_HD));
    }

    if (verify_m < 2) verify_m = 2;
    if (verify_m > Q4_DFLASH2_MAX_M) verify_m = Q4_DFLASH2_MAX_M;
    df->verify_m = verify_m;
    q4_mtp_snaps_init(&df->snaps, main_m->layers, verify_m);
    df->ema_accept = 0.72f;
    df->enabled = 1;
    fprintf(stderr, "[DFLASH2] Loaded %s (%.1f MiB weights + 10.0 MiB BF16 KV, verify_m=%d, taps=[19,23,27,31,35])\n",
            path, (double)df->arena_bytes / (1024.0 * 1024.0), df->verify_m);
    return 0;
}

static inline void df2_rmsnorm_1c(const float *x, const uint16_t *w, int dim, float *out) {
    double ss = 0.0;
    for (int i = 0; i < dim; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)dim) + Q4_DFLASH2_EPS);
    for (int i = 0; i < dim; i++) out[i] = x[i] * inv * bf16_to_f32(w[i]);
}

static inline void df2_rope_neox(float *vec, int n_heads, int pos, const float *inv_freq) {
    const int half = Q4_DFLASH2_HD / 2;
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + h * Q4_DFLASH2_HD;
        for (int j = 0; j < half; j++) {
            float ang = (float)pos * inv_freq[j];
            float c = cosf(ang), s = sinf(ang);
            float x0 = vh[j], x1 = vh[j + half];
            vh[j]        = x0 * c - x1 * s;
            vh[j + half] = x0 * s + x1 * c;
        }
    }
}

static inline uint16_t *df2_kv_ptr(uint16_t *base, int layer, int hkv, int slot) {
    size_t idx = (((size_t)layer * Q4_DFLASH2_HKV + (size_t)hkv) * Q4_DFLASH2_WINDOW + (size_t)slot) * Q4_DFLASH2_HD;
    return base + idx;
}

/* Exact DFlashGroupedConv (SGLang dflash.py L901-915):
 *   base_kernel: [2, 2, 2048] (side=0 input, side=1 output; tap=0 current, tap=1 prev)
 *   delta:       [B, 2, 2, 128] (reshaped from kernel_projection output [B, 512]) */
static inline void df2_grouped_conv_apply(
    const float *x,
    const float *delta_all,
    const uint16_t *base_kernel,
    int side,
    int B,
    float *out
) {
    const uint16_t *b0 = base_kernel + (size_t)(side * 2 + 0) * Q4_DFLASH2_HIDDEN;
    const uint16_t *b1 = base_kernel + (size_t)(side * 2 + 1) * Q4_DFLASH2_HIDDEN;
    for (int t = 0; t < B; t++) {
        const float *cur = x + (size_t)t * Q4_DFLASH2_HIDDEN;
        const float *prv = (t > 0) ? (x + (size_t)(t - 1) * Q4_DFLASH2_HIDDEN) : NULL;
        const float *d0 = delta_all + (size_t)t * 512u + (size_t)(side * 2 + 0) * Q4_DFLASH2_CONV_NG;
        const float *d1 = delta_all + (size_t)t * 512u + (size_t)(side * 2 + 1) * Q4_DFLASH2_CONV_NG;
        float *dst = out + (size_t)t * Q4_DFLASH2_HIDDEN;
        for (int g = 0; g < Q4_DFLASH2_CONV_NG; g++) {
            float dg0 = d0[g];
            float dg1 = d1[g];
            int c0 = g * Q4_DFLASH2_CONV_GSZ;
#if defined(__aarch64__)
            float32x4_t vdg0 = vdupq_n_f32(dg0);
            float32x4_t vdg1 = vdupq_n_f32(dg1);
            for (int c = c0; c < c0 + Q4_DFLASH2_CONV_GSZ; c += 8) {
                uint16x8_t kb0 = vld1q_u16(b0 + c);
                float32x4_t k0l = vaddq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(kb0), 16)), vdg0);
                float32x4_t k0h = vaddq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(kb0), 16)), vdg0);
                float32x4_t vl = vmulq_f32(k0l, vld1q_f32(cur + c));
                float32x4_t vh = vmulq_f32(k0h, vld1q_f32(cur + c + 4));
                if (prv) {
                    uint16x8_t kb1 = vld1q_u16(b1 + c);
                    float32x4_t k1l = vaddq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(kb1), 16)), vdg1);
                    float32x4_t k1h = vaddq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(kb1), 16)), vdg1);
                    vl = vfmaq_f32(vl, k1l, vld1q_f32(prv + c));
                    vh = vfmaq_f32(vh, k1h, vld1q_f32(prv + c + 4));
                }
                vst1q_f32(dst + c, vl);
                vst1q_f32(dst + c + 4, vh);
            }
#else
            for (int c = c0; c < c0 + Q4_DFLASH2_CONV_GSZ; c++) {
                float v = (bf16_to_f32(b0[c]) + dg0) * cur[c];
                if (prv) v += (bf16_to_f32(b1[c]) + dg1) * prv[c];
                dst[c] = v;
            }
#endif
        }
    }
}

/* Safe Q8_G64 GEMM for df->fc (in_dim=10240 > Q4_CD=8192, so xq_cpu_t cannot hold it) */
typedef struct {
    const qmat_t *m;
    const float  *x_all;
    int           B;
    float        *y_all;
} df2_fc_ctx_t;

static void df2_fc_gemm_slice(int tid, int nt, void *vctx) {
    const df2_fc_ctx_t *c = (const df2_fc_ctx_t *)vctx;
    const qmat_t *m = c->m;
    const int M = m->out_dim, K = m->in_dim, ng = K / 64, B = c->B;
    const int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
    const uint8_t *w8 = (const uint8_t *)m->w;
    for (int r = r0; r < r1; r++) {
        const uint8_t  *wr = w8   + (size_t)r * (size_t)K;
        const uint16_t *sr = m->s + (size_t)r * (size_t)ng;
        const uint16_t *br = m->b + (size_t)r * (size_t)ng;
        if (B <= 8) {
            float acc[8];
            for (int b = 0; b < B; b++) acc[b] = 0.0f;
            for (int g = 0; g < ng; g++) {
                float sc = bf16_to_f32(sr[g]);
                float bi = bf16_to_f32(br[g]);
                const uint8_t *wg = wr + (size_t)g * 64u;
#if defined(__aarch64__)
                float32x4_t wf[16];
                for (int q = 0; q < 4; q++) {
                    uint8x16_t vu = vld1q_u8(wg + q * 16);
                    uint16x8_t lo16 = vmovl_u8(vget_low_u8(vu));
                    uint16x8_t hi16 = vmovl_u8(vget_high_u8(vu));
                    wf[q * 4 + 0] = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
                    wf[q * 4 + 1] = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
                    wf[q * 4 + 2] = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
                    wf[q * 4 + 3] = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
                }
                for (int b = 0; b < B; b++) {
                    const float *xg = c->x_all + (size_t)b * (size_t)K + (size_t)g * 64u;
                    float32x4_t vsg0 = vdupq_n_f32(0.0f), vsg1 = vdupq_n_f32(0.0f);
                    float32x4_t vsx0 = vdupq_n_f32(0.0f), vsx1 = vdupq_n_f32(0.0f);
                    for (int k = 0; k < 16; k += 2) {
                        float32x4_t x0 = vld1q_f32(xg + k * 4);
                        float32x4_t x1 = vld1q_f32(xg + (k + 1) * 4);
                        vsg0 = vfmaq_f32(vsg0, wf[k], x0);
                        vsg1 = vfmaq_f32(vsg1, wf[k + 1], x1);
                        vsx0 = vaddq_f32(vsx0, x0);
                        vsx1 = vaddq_f32(vsx1, x1);
                    }
                    float sg = vaddvq_f32(vaddq_f32(vsg0, vsg1));
                    float sx = vaddvq_f32(vaddq_f32(vsx0, vsx1));
                    acc[b] += sc * sg + bi * sx;
                }
#else
                for (int b = 0; b < B; b++) {
                    const float *xg = c->x_all + (size_t)b * (size_t)K + (size_t)g * 64u;
                    float sg = 0.0f, sx = 0.0f;
                    for (int i = 0; i < 64; i++) {
                        sg += (float)wg[i] * xg[i];
                        sx += xg[i];
                    }
                    acc[b] += sc * sg + bi * sx;
                }
#endif
            }
            for (int b = 0; b < B; b++) c->y_all[(size_t)b * (size_t)M + (size_t)r] = acc[b];
        } else {
            for (int b = 0; b < B; b++) {
                const float *xb = c->x_all + (size_t)b * (size_t)K;
                float acc = 0.0f;
                for (int g = 0; g < ng; g++) {
                    float sc = bf16_to_f32(sr[g]);
                    float bi = bf16_to_f32(br[g]);
                    const uint8_t *wg = wr + (size_t)g * 64u;
                    const float   *xg = xb + (size_t)g * 64u;
#if defined(__aarch64__)
                    float32x4_t vsg0 = vdupq_n_f32(0.0f), vsg1 = vdupq_n_f32(0.0f);
                    float32x4_t vsx0 = vdupq_n_f32(0.0f), vsx1 = vdupq_n_f32(0.0f);
                    for (int q = 0; q < 4; q++) {
                        uint8x16_t vu = vld1q_u8(wg + q * 16);
                        uint16x8_t lo16 = vmovl_u8(vget_low_u8(vu));
                        uint16x8_t hi16 = vmovl_u8(vget_high_u8(vu));
                        const float *xq = xg + q * 16;
                        float32x4_t x0 = vld1q_f32(xq + 0), x1 = vld1q_f32(xq + 4);
                        float32x4_t x2 = vld1q_f32(xq + 8), x3 = vld1q_f32(xq + 12);
                        vsg0 = vfmaq_f32(vsg0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), x0);
                        vsg1 = vfmaq_f32(vsg1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), x1);
                        vsg0 = vfmaq_f32(vsg0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), x2);
                        vsg1 = vfmaq_f32(vsg1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), x3);
                        vsx0 = vaddq_f32(vsx0, vaddq_f32(x0, x2));
                        vsx1 = vaddq_f32(vsx1, vaddq_f32(x1, x3));
                    }
                    float sg = vaddvq_f32(vaddq_f32(vsg0, vsg1));
                    float sx = vaddvq_f32(vaddq_f32(vsx0, vsx1));
#else
                    float sg = 0.0f, sx = 0.0f;
                    for (int i = 0; i < 64; i++) {
                        sg += (float)wg[i] * xg[i];
                        sx += xg[i];
                    }
#endif
                    acc += sc * sg + bi * sx;
                }
                c->y_all[(size_t)b * (size_t)M + (size_t)r] = acc;
            }
        }
    }
}

/* Materialize target auxiliary hidden states [n_toks, 5 * 2048] into DFlash2 sliding KV ring. */
static void q4_dflash2_ingest_ctx(
    q4_dflash2_t *df,
    q4_model_t *main_m,
    const float *tap_all,
    int n_toks,
    int start_pos
) {
    if (!df || !df->enabled || n_toks <= 0) return;
    for (int t0 = 0; t0 < n_toks; t0 += 32) {
        int cb = n_toks - t0;
        if (cb > 32) cb = 32;
        df2_fc_ctx_t fc_ctx = { &df->fc, tap_all + (size_t)t0 * 10240u, cb, df->ctx_h };
        cpu_pool_run(&main_m->pool, df2_fc_gemm_slice, &fc_ctx);
        for (int b = 0; b < cb; b++) {
            float *hb = df->ctx_h + (size_t)b * Q4_DFLASH2_HIDDEN;
            df2_rmsnorm_1c(hb, df->hidden_norm, Q4_DFLASH2_HIDDEN, hb);
        }
        for (int l = 0; l < Q4_DFLASH2_N_LAYERS; l++) {
            const df2_layer_t *lw = &df->layers[l];
            for (int b0 = 0; b0 < cb; b0 += Q4_DFLASH2_MAX_M) {
                int sb = cb - b0;
                if (sb > Q4_DFLASH2_MAX_M) sb = Q4_DFLASH2_MAX_M;
                const float *hb0 = df->ctx_h + (size_t)b0 * Q4_DFLASH2_HIDDEN;
                qmat_gemm_cpu(&main_m->pool, &lw->k_proj, hb0, sb, df->scr_k);
                qmat_gemm_cpu(&main_m->pool, &lw->v_proj, hb0, sb, df->scr_v);
                for (int b = 0; b < sb; b++) {
                    float *kb = df->scr_k + (size_t)b * Q4_DFLASH2_KV_DIM;
                    float *vb = df->scr_v + (size_t)b * Q4_DFLASH2_KV_DIM;
                    for (int hk = 0; hk < Q4_DFLASH2_HKV; hk++) {
                        df2_rmsnorm_1c(kb + hk * Q4_DFLASH2_HD, lw->k_norm, Q4_DFLASH2_HD, kb + hk * Q4_DFLASH2_HD);
                    }
                    int pos = start_pos + t0 + b0 + b;
                    df2_rope_neox(kb, Q4_DFLASH2_HKV, pos, df->rope_inv_freq);
                    int slot = (df->kv_head_idx + b0 + b) % Q4_DFLASH2_WINDOW;
                    for (int hk = 0; hk < Q4_DFLASH2_HKV; hk++) {
                        uint16_t *kd = df2_kv_ptr(df->kv_k, l, hk, slot);
                        uint16_t *vd = df2_kv_ptr(df->kv_v, l, hk, slot);
                        for (int d = 0; d < Q4_DFLASH2_HD; d++) {
                            kd[d] = df2_f32_to_bf16(kb[hk * Q4_DFLASH2_HD + d]);
                            vd[d] = df2_f32_to_bf16(vb[hk * Q4_DFLASH2_HD + d]);
                        }
                    }
                }
            }
        }
        df->kv_head_idx = (df->kv_head_idx + cb) % Q4_DFLASH2_WINDOW;
        df->kv_pos = start_pos + t0 + cb;
        df->kv_len += cb;
        if (df->kv_len > Q4_DFLASH2_WINDOW) df->kv_len = Q4_DFLASH2_WINDOW;
    }
}

/* Parallel NEON-vectorized causal GQA over [sliding_ctx_KV, block_KV[0..b]] */
typedef struct {
    const q4_dflash2_t *df;
    int   layer;
    int   B;
    int   ctx_len;
    int   head_idx;
    float scale;
} df2_gqa_ctx_t;

static void df2_gqa_worker(int tid, int nt, void *vctx) {
    const df2_gqa_ctx_t *c = (const df2_gqa_ctx_t *)vctx;
    const q4_dflash2_t *df = c->df;
    const int l = c->layer;
    const int B = c->B;
    const int ctx_len = c->ctx_len;
    const int head_idx = c->head_idx;
    const float scale = c->scale;
    const int start_slot = (head_idx - ctx_len + Q4_DFLASH2_WINDOW) % Q4_DFLASH2_WINDOW;
    const int total_jobs = B * Q4_DFLASH2_HQ;
    float scores[Q4_DFLASH2_WINDOW + Q4_DFLASH2_MAX_M];

    for (int job = tid; job < total_jobs; job += nt) {
        int b  = job / Q4_DFLASH2_HQ;
        int hq = job % Q4_DFLASH2_HQ;
        int hk = hq / (Q4_DFLASH2_HQ / Q4_DFLASH2_HKV);
        int n_keys = ctx_len + b + 1;
        const float *qh = df->scr_q + (size_t)b * Q4_DFLASH2_HIDDEN + hq * Q4_DFLASH2_HD;
        float *oh = df->scr_sub + (size_t)b * Q4_DFLASH2_HIDDEN + hq * Q4_DFLASH2_HD;
        const uint16_t *k_base = df2_kv_ptr(df->kv_k, l, hk, 0);
        const uint16_t *v_base = df2_kv_ptr(df->kv_v, l, hk, 0);
        float max_s = -1e30f;

        /* Sliding context keys (contiguous ring segments) */
        int first_seg = Q4_DFLASH2_WINDOW - start_slot;
        if (first_seg > ctx_len) first_seg = ctx_len;

#if defined(__aarch64__)
        for (int pass = 0; pass < 2; pass++) {
            int ci0 = (pass == 0) ? 0 : first_seg;
            int cnt = (pass == 0) ? first_seg : (ctx_len - first_seg);
            int s0  = (pass == 0) ? start_slot : 0;
            const uint16_t *kh = k_base + (size_t)s0 * Q4_DFLASH2_HD;
            for (int i = 0; i < cnt; i++, kh += Q4_DFLASH2_HD) {
                float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
                for (int d = 0; d < Q4_DFLASH2_HD; d += 16) {
                    uint16x8_t k0 = vld1q_u16(kh + d);
                    uint16x8_t k1 = vld1q_u16(kh + d + 8);
                    acc0 = vfmaq_f32(acc0, vld1q_f32(qh + d),      vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(k0), 16)));
                    acc1 = vfmaq_f32(acc1, vld1q_f32(qh + d + 4),  vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(k0), 16)));
                    acc2 = vfmaq_f32(acc2, vld1q_f32(qh + d + 8),  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(k1), 16)));
                    acc3 = vfmaq_f32(acc3, vld1q_f32(qh + d + 12), vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(k1), 16)));
                }
                float sc = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) * scale;
                scores[ci0 + i] = sc;
                if (sc > max_s) max_s = sc;
            }
        }
        /* Block keys 0..b (causal) */
        for (int bi = 0; bi <= b; bi++) {
            const float *kh = df->scr_k + (size_t)bi * Q4_DFLASH2_KV_DIM + hk * Q4_DFLASH2_HD;
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            for (int d = 0; d < Q4_DFLASH2_HD; d += 16) {
                acc0 = vfmaq_f32(acc0, vld1q_f32(qh + d),      vld1q_f32(kh + d));
                acc1 = vfmaq_f32(acc1, vld1q_f32(qh + d + 4),  vld1q_f32(kh + d + 4));
                acc2 = vfmaq_f32(acc2, vld1q_f32(qh + d + 8),  vld1q_f32(kh + d + 8));
                acc3 = vfmaq_f32(acc3, vld1q_f32(qh + d + 12), vld1q_f32(kh + d + 12));
            }
            float sc = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) * scale;
            scores[ctx_len + bi] = sc;
            if (sc > max_s) max_s = sc;
        }
        /* Vectorized softmax */
        float32x4_t vmax = vdupq_n_f32(max_s);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int ki = 0;
        for (; ki + 3 < n_keys; ki += 4) {
            float32x4_t e = fast_expq_f32(vsubq_f32(vld1q_f32(scores + ki), vmax));
            vst1q_f32(scores + ki, e);
            vsum = vaddq_f32(vsum, e);
        }
        float sum_e = vaddvq_f32(vsum);
        for (; ki < n_keys; ki++) {
            float e = expf(scores[ki] - max_s);
            scores[ki] = e;
            sum_e += e;
        }
        float inv_s = 1.0f / (sum_e + 1e-12f);

        /* Weighted sum of V (keep output in 32 NEON registers -> 0 inner stores!) */
        float32x4_t ov[Q4_DFLASH2_HD / 4];
        for (int g = 0; g < Q4_DFLASH2_HD / 4; g++) ov[g] = vdupq_n_f32(0.0f);

        for (int pass = 0; pass < 2; pass++) {
            int ci0 = (pass == 0) ? 0 : first_seg;
            int cnt = (pass == 0) ? first_seg : (ctx_len - first_seg);
            int s0  = (pass == 0) ? start_slot : 0;
            const uint16_t *vh = v_base + (size_t)s0 * Q4_DFLASH2_HD;
            for (int i = 0; i < cnt; i++, vh += Q4_DFLASH2_HD) {
                float32x4_t vp = vdupq_n_f32(scores[ci0 + i] * inv_s);
                for (int d = 0; d < Q4_DFLASH2_HD; d += 8) {
                    uint16x8_t vraw = vld1q_u16(vh + d);
                    int g = d >> 2;
                    ov[g]     = vfmaq_f32(ov[g],     vp, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vraw), 16)));
                    ov[g + 1] = vfmaq_f32(ov[g + 1], vp, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vraw), 16)));
                }
            }
        }
        for (int bi = 0; bi <= b; bi++) {
            float32x4_t vp = vdupq_n_f32(scores[ctx_len + bi] * inv_s);
            const float *vh = df->scr_v + (size_t)bi * Q4_DFLASH2_KV_DIM + hk * Q4_DFLASH2_HD;
            for (int g = 0; g < Q4_DFLASH2_HD / 4; g++) {
                ov[g] = vfmaq_f32(ov[g], vp, vld1q_f32(vh + g * 4));
            }
        }
        for (int g = 0; g < Q4_DFLASH2_HD / 4; g++) {
            vst1q_f32(oh + g * 4, ov[g]);
        }
#else
        for (int ci = 0; ci < ctx_len; ci++) {
            int slot = (start_slot + ci) % Q4_DFLASH2_WINDOW;
            const uint16_t *kh = k_base + (size_t)slot * Q4_DFLASH2_HD;
            float dot = 0.0f;
            for (int d = 0; d < Q4_DFLASH2_HD; d++) dot += qh[d] * bf16_to_f32(kh[d]);
            float sc = dot * scale;
            scores[ci] = sc;
            if (sc > max_s) max_s = sc;
        }
        for (int bi = 0; bi <= b; bi++) {
            const float *kh = df->scr_k + (size_t)bi * Q4_DFLASH2_KV_DIM + hk * Q4_DFLASH2_HD;
            float dot = 0.0f;
            for (int d = 0; d < Q4_DFLASH2_HD; d++) dot += qh[d] * kh[d];
            float sc = dot * scale;
            scores[ctx_len + bi] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (int ki = 0; ki < n_keys; ki++) {
            float e = expf(scores[ki] - max_s);
            scores[ki] = e;
            sum_e += e;
        }
        float inv_s = 1.0f / (sum_e + 1e-12f);
        for (int d = 0; d < Q4_DFLASH2_HD; d++) oh[d] = 0.0f;
        for (int ci = 0; ci < ctx_len; ci++) {
            float p = scores[ci] * inv_s;
            int slot = (start_slot + ci) % Q4_DFLASH2_WINDOW;
            const uint16_t *vh = v_base + (size_t)slot * Q4_DFLASH2_HD;
            for (int d = 0; d < Q4_DFLASH2_HD; d++) oh[d] += p * bf16_to_f32(vh[d]);
        }
        for (int bi = 0; bi <= b; bi++) {
            float p = scores[ctx_len + bi] * inv_s;
            const float *vh = df->scr_v + (size_t)bi * Q4_DFLASH2_KV_DIM + hk * Q4_DFLASH2_HD;
            for (int d = 0; d < Q4_DFLASH2_HD; d++) oh[d] += p * vh[d];
        }
#endif
    }
}

/* Draft (verify_m - 1) candidate tokens via DFlash2 5-layer backbone + CandidateSelector. */
static int q4_dflash2_draft_block(
    q4_dflash2_t *df,
    q4_model_t *main_m,
    int32_t anchor_tok,
    int verify_m,
    float *logits_scratch, /* [Q4_VOCAB] */
    int32_t *out_draft_toks /* [verify_m - 1] */
) {
    if (verify_m < 2) return 0;
    if (verify_m > Q4_DFLASH2_MAX_M) verify_m = Q4_DFLASH2_MAX_M;
    const int B = verify_m;

    for (int b = 0; b < B; b++) {
        int32_t tk = (b == 0) ? anchor_tok : Q4_DFLASH2_MASK_TOK;
        lookup_embed(main_m, tk, df->scr_h + (size_t)b * Q4_DFLASH2_HIDDEN);
    }

    const int base_pos = df->kv_pos;
    const int ctx_len = df->kv_len;
    const float scale = 1.0f / sqrtf((float)Q4_DFLASH2_HD);

    for (int l = 0; l < Q4_DFLASH2_N_LAYERS; l++) {
        const df2_layer_t *lw = &df->layers[l];
        /* Pre-attention RMSNorm + residual save */
        memcpy(df->scr_res, df->scr_h, (size_t)B * Q4_DFLASH2_HIDDEN * sizeof(float));
        for (int b = 0; b < B; b++) {
            df2_rmsnorm_1c(df->scr_h + (size_t)b * Q4_DFLASH2_HIDDEN, lw->input_ln,
                           Q4_DFLASH2_HIDDEN, df->scr_norm + (size_t)b * Q4_DFLASH2_HIDDEN);
        }
        /* attention_conv prepare */
        qmat_gemm_cpu(&main_m->pool, &lw->attn_conv_proj, df->scr_norm, B, df->scr_conv_d);
        df2_grouped_conv_apply(df->scr_norm, df->scr_conv_d, lw->attn_conv_base, 0, B, df->scr_sub);

        /* Q, K, V projections + QK norm + Neox RoPE */
        qmat_gemm_cpu(&main_m->pool, &lw->q_proj, df->scr_sub, B, df->scr_q);
        qmat_gemm_cpu(&main_m->pool, &lw->k_proj, df->scr_sub, B, df->scr_k);
        qmat_gemm_cpu(&main_m->pool, &lw->v_proj, df->scr_sub, B, df->scr_v);
        for (int b = 0; b < B; b++) {
            float *qb = df->scr_q + (size_t)b * Q4_DFLASH2_HIDDEN;
            float *kb = df->scr_k + (size_t)b * Q4_DFLASH2_KV_DIM;
            for (int hq = 0; hq < Q4_DFLASH2_HQ; hq++)
                df2_rmsnorm_1c(qb + hq * Q4_DFLASH2_HD, lw->q_norm, Q4_DFLASH2_HD, qb + hq * Q4_DFLASH2_HD);
            for (int hk = 0; hk < Q4_DFLASH2_HKV; hk++)
                df2_rmsnorm_1c(kb + hk * Q4_DFLASH2_HD, lw->k_norm, Q4_DFLASH2_HD, kb + hk * Q4_DFLASH2_HD);
            df2_rope_neox(qb, Q4_DFLASH2_HQ,  base_pos + b, df->rope_inv_freq);
            df2_rope_neox(kb, Q4_DFLASH2_HKV, base_pos + b, df->rope_inv_freq);
        }

        /* Parallel NEON causal GQA over [sliding_ctx_KV, block_KV[0..b]] */
        df2_gqa_ctx_t gqa_ctx = { df, l, B, ctx_len, df->kv_head_idx, scale };
        cpu_pool_run(&main_m->pool, df2_gqa_worker, &gqa_ctx);

        qmat_gemm_cpu(&main_m->pool, &lw->o_proj, df->scr_sub, B, df->scr_norm);
        df2_grouped_conv_apply(df->scr_norm, df->scr_conv_d, lw->attn_conv_base, 1, B, df->scr_sub);
        for (int i = 0; i < B * Q4_DFLASH2_HIDDEN; i++) df->scr_h[i] = df->scr_res[i] + df->scr_sub[i];

        /* Post-attention RMSNorm + MLP conv + SwiGLU MLP */
        memcpy(df->scr_res, df->scr_h, (size_t)B * Q4_DFLASH2_HIDDEN * sizeof(float));
        for (int b = 0; b < B; b++) {
            df2_rmsnorm_1c(df->scr_h + (size_t)b * Q4_DFLASH2_HIDDEN, lw->post_attn_ln,
                           Q4_DFLASH2_HIDDEN, df->scr_norm + (size_t)b * Q4_DFLASH2_HIDDEN);
        }
        qmat_gemm_cpu(&main_m->pool, &lw->mlp_conv_proj, df->scr_norm, B, df->scr_conv_d);
        df2_grouped_conv_apply(df->scr_norm, df->scr_conv_d, lw->mlp_conv_base, 0, B, df->scr_sub);

        qmat_gemm_cpu(&main_m->pool, &lw->gate_proj, df->scr_sub, B, df->scr_gate);
        qmat_gemm_cpu(&main_m->pool, &lw->up_proj,   df->scr_sub, B, df->scr_up);
        const int n_ffn = B * Q4_DFLASH2_FFN;
        int fi = 0;
#if defined(__aarch64__)
        for (; fi + 3 < n_ffn; fi += 4) {
            vst1q_f32(df->scr_gate + fi, vmulq_f32(fast_siluq_f32(vld1q_f32(df->scr_gate + fi)), vld1q_f32(df->scr_up + fi)));
        }
#endif
        for (; fi < n_ffn; fi++) {
            float g = df->scr_gate[fi];
            df->scr_gate[fi] = (g / (1.0f + expf(-g))) * df->scr_up[fi];
        }
        qmat_gemm_cpu(&main_m->pool, &lw->down_proj, df->scr_gate, B, df->scr_norm);
        df2_grouped_conv_apply(df->scr_norm, df->scr_conv_d, lw->mlp_conv_base, 1, B, df->scr_sub);
        for (int i = 0; i < B * Q4_DFLASH2_HIDDEN; i++) df->scr_h[i] = df->scr_res[i] + df->scr_sub[i];
    }

    /* Final RMSNorm */
    for (int b = 0; b < B; b++) {
        df2_rmsnorm_1c(df->scr_h + (size_t)b * Q4_DFLASH2_HIDDEN, df->final_norm,
                       Q4_DFLASH2_HIDDEN, df->scr_norm + (size_t)b * Q4_DFLASH2_HIDDEN);
    }

    /* CandidateSelector greedy path walk over top-16 target lm_head candidates per proposal slot 1..B-1 */
    const int n_draft = B - 1;
    int32_t slot_cand_ids[Q4_DFLASH2_MAX_M][Q4_DFLASH2_SEL_TOPK];
    float   slot_cand_vals[Q4_DFLASH2_MAX_M][Q4_DFLASH2_SEL_TOPK];
#ifdef Q4_HAS_HEXAGON_NPU
    if (main_m->npu.enabled && main_m->dense.lm_head_npu_split) {
        for (int s0 = 0; s0 < n_draft; s0 += 6) {
            int sb = (n_draft - s0 > 6) ? 6 : (n_draft - s0);
            run_lm_head_top48_npu(main_m, df->scr_norm + (size_t)(1 + s0) * Q4_DFLASH2_HIDDEN, sb);
            for (int i = 0; i < sb; i++) {
                for (int k = 0; k < Q4_DFLASH2_SEL_TOPK; k++) {
                    slot_cand_ids[s0 + i][k]  = main_m->last_top48[i][k].id;
                    slot_cand_vals[s0 + i][k] = main_m->last_top48[i][k].val;
                }
            }
        }
        main_m->has_top48 = 0;
    } else
#endif
    {
        for (int s = 1; s < B; s++) {
            const float *hs = df->scr_norm + (size_t)s * Q4_DFLASH2_HIDDEN;
            run_lm_head(main_m, hs, logits_scratch);
            main_m->has_top48 = 0;

            int32_t *c_ids = slot_cand_ids[s - 1];
            float   *c_vals = slot_cand_vals[s - 1];
            int filled = 0, min_i = 0;
            float min_v = 1e30f;
            for (int v = 0; v < Q4_VOCAB; v++) {
                float val = logits_scratch[v];
                if (filled < Q4_DFLASH2_SEL_TOPK) {
                    c_ids[filled] = v;
                    c_vals[filled] = val;
                    filled++;
                    if (filled == Q4_DFLASH2_SEL_TOPK) {
                        min_i = 0; min_v = c_vals[0];
                        for (int k = 1; k < Q4_DFLASH2_SEL_TOPK; k++)
                            if (c_vals[k] < min_v) { min_v = c_vals[k]; min_i = k; }
                    }
                } else if (val > min_v) {
                    c_ids[min_i] = v;
                    c_vals[min_i] = val;
                    min_i = 0; min_v = c_vals[0];
                    for (int k = 1; k < Q4_DFLASH2_SEL_TOPK; k++)
                        if (c_vals[k] < min_v) { min_v = c_vals[k]; min_i = k; }
                }
            }
        }
    }

    /* EVICT: compute minimum top-1 draft confidence via 16-elem softmax (0 extra GEMV cost) */
    float min_top1_prob = 1.0f;
    for (int s = 1; s < B; s++) {
        const float *cv = slot_cand_vals[s - 1];
        float mx = cv[0];
        for (int k = 1; k < Q4_DFLASH2_SEL_TOPK; k++) if (cv[k] > mx) mx = cv[k];
        float sum_e = 0.0f;
        for (int k = 0; k < Q4_DFLASH2_SEL_TOPK; k++) sum_e += expf(cv[k] - mx);
        float p1 = (sum_e > 1e-30f) ? (1.0f / sum_e) : 0.0f;
        if (p1 < min_top1_prob) min_top1_prob = p1;
    }
    df->last_min_top1_prob = min_top1_prob;

    int32_t prev_tok = anchor_tok;
    for (int s = 1; s < B; s++) {
        const float *hs = df->scr_norm + (size_t)s * Q4_DFLASH2_HIDDEN;
        const int32_t *cand_ids = slot_cand_ids[s - 1];
        const float   *cand_vals = slot_cand_vals[s - 1];

        /* Exact bilinear transition scoring: unary(c) + <pred_cb[prev] * h_proj(hs), succ_cb[c]> */
        float h_proj[Q4_DFLASH2_SEL_RANK];
        float pred_vec[Q4_DFLASH2_SEL_RANK];
        float succ_vec[Q4_DFLASH2_SEL_RANK];
        qmat_gemm_cpu(&main_m->pool, &df->sel_h_proj, hs, 1, h_proj);
        df2_dequant_q4_row(&df->sel_pred_cb, prev_tok, pred_vec);

        int32_t best_tok = cand_ids[0];
        float best_sc = -1e30f;
        for (int k = 0; k < Q4_DFLASH2_SEL_TOPK; k++) {
            df2_dequant_q4_row(&df->sel_succ_cb, cand_ids[k], succ_vec);
            float sc = q4_dflash2_candidate_score(cand_vals[k], pred_vec, h_proj, succ_vec, Q4_DFLASH2_SEL_RANK);
            if (sc > best_sc) { best_sc = sc; best_tok = cand_ids[k]; }
        }
        out_draft_toks[s - 1] = best_tok;
        prev_tok = best_tok;
    }
    return n_draft;
}

#endif /* QWEN4_ENGINE_BUILD */

#endif /* QWEN4_DFLASH2_H */
