#ifndef QWEN4_ROUTING_H
#define QWEN4_ROUTING_H

/* Stack 2 (M4): CECAR/PSR cache-aware tail routing + ACE (80 KiB) dual-threshold pruning
 * + EMNLP 2026 Eq. 4 norm calibration + MoE-Spec tail cap + EVICT dynamic M contraction.
 *
 * Host-testable header (no NPU / Android dependencies).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef Q4_LAYERS
#define Q4_LAYERS 40
#endif
#ifndef Q4_N_EXPERTS
#define Q4_N_EXPERTS 256
#endif
#ifndef Q4_TOP_K
#define Q4_TOP_K 8
#endif

#define Q4_ACE_MAGIC "Q4ACE001"
#define Q4_ACE_HDR_BYTES 64

typedef struct {
    int loaded;
    uint32_t flags;
    float gsp[Q4_LAYERS][Q4_N_EXPERTS];
    float rcr[Q4_LAYERS][Q4_N_EXPERTS];
} q4_ace_table_t;

typedef struct {
    int   cecar_enable;       /* 0 = off (default), 1 = on */
    int   cecar_tau;          /* unconditional natural top-tau preserved (default 2) */
    int   cecar_m;            /* margin anchor rank z_[1] - z_[m] (default 16) */
    float cecar_alpha;        /* residency bonus strength relative to delta (default 0.35f) */

    int   ace_enable;         /* 0 = off (default), 1 = on */
    float ace_thresh;         /* dual-threshold tail skip threshold (default 0.06f) */
    int   ace_min_k;          /* minimum surviving experts per token (default 5) */
    float ace_rel_thresh;     /* relative importance prune threshold vs imp_mean (0 = off) */

    int   eq4_enable;         /* -1 = auto ON when k_eff < 8, 1 = forced ON, 0 = OFF */

    int   spec_tail_ram_only; /* MoE-Spec: restrict pos >= 3 when B >= 4 to RAM-resident experts */
    int   max_ufs_miss;       /* per-layer unique cold UFS miss cap (0 = unlimited) */

    int   evict_enable;       /* EVICT dynamic verify_m contraction */
    float evict_prob_thresh;  /* drop M when min draft top-1 prob < thresh (default 0.45f) */
    int   evict_miss_thresh;  /* drop M when round unique misses > thresh (default 60) */
} q4_routing_cfg_t;

static inline void q4_routing_cfg_init(q4_routing_cfg_t *c) {
    memset(c, 0, sizeof(*c));
    c->cecar_tau         = 2;
    c->cecar_m           = 16;
    c->cecar_alpha       = 0.15f;
    c->ace_thresh        = 0.06f;
    c->ace_min_k         = 5;
    c->ace_rel_thresh    = 0.0f;
    c->eq4_enable        = -1;
    c->evict_prob_thresh = 0.45f;
    c->evict_miss_thresh = 60;
}

static inline int q4_ace_load(q4_ace_table_t *t, const char *path) {
    memset(t, 0, sizeof(*t));
    if (!path || !path[0]) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint8_t hdr[Q4_ACE_HDR_BYTES];
    if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr)) { fclose(f); return -2; }
    if (memcmp(hdr, Q4_ACE_MAGIC, 8) != 0) { fclose(f); return -3; }
    uint32_t ver = 0, nl = 0, ne = 0, fl = 0;
    memcpy(&ver, hdr + 8, 4);
    memcpy(&nl,  hdr + 12, 4);
    memcpy(&ne,  hdr + 16, 4);
    memcpy(&fl,  hdr + 20, 4);
    if (ver != 1u || nl != Q4_LAYERS || ne != Q4_N_EXPERTS) { fclose(f); return -4; }
    size_t n = (size_t)Q4_LAYERS * (size_t)Q4_N_EXPERTS;
    if (fread(t->gsp, sizeof(float), n, f) != n ||
        fread(t->rcr, sizeof(float), n, f) != n) {
        fclose(f);
        memset(t, 0, sizeof(*t));
        return -5;
    }
    fclose(f);
    t->flags = fl;
    t->loaded = 1;
    return 0;
}

static inline int q4_routing_active(const q4_routing_cfg_t *c) {
    return c && (c->cecar_enable || c->ace_enable || c->spec_tail_ram_only || c->max_ufs_miss > 0);
}

/* Full single-token routing: CECAR/PSR + ACE + MoE-Spec tail RAM-only + EMNLP Eq. 4.
 * Always computes final combination weights strictly from UNMODIFIED original logits! */
static inline void q4_route_select_token(
    int layer,
    int tok_pos_in_batch,
    int B,
    int act_k,
    const float raw_logits[Q4_N_EXPERTS],
    const uint8_t is_resident[Q4_N_EXPERTS],
    const uint8_t freq[Q4_N_EXPERTS],
    const q4_ace_table_t *ace,
    const q4_routing_cfg_t *cfg,
    int out_idx[Q4_TOP_K],
    float out_w[Q4_TOP_K],
    int *out_k,
    int out_is_nat_tau[Q4_TOP_K]
) {
    if (act_k < 1) act_k = 1;
    if (act_k > Q4_TOP_K) act_k = Q4_TOP_K;
    int tau = cfg ? cfg->cecar_tau : 2;
    if (tau < 1) tau = 1;
    if (tau > act_k) tau = act_k;
    int m_rank = cfg ? cfg->cecar_m : 16;
    if (m_rank < 2) m_rank = 2;
    if (m_rank > Q4_N_EXPERTS) m_rank = Q4_N_EXPERTS;

    /* 1. Softmax over unmodified raw logits */
    float max_l = raw_logits[0];
    for (int i = 1; i < Q4_N_EXPERTS; i++) if (raw_logits[i] > max_l) max_l = raw_logits[i];
    float p[Q4_N_EXPERTS];
    float sum_e = 0.0f;
    for (int i = 0; i < Q4_N_EXPERTS; i++) {
        p[i] = expf(raw_logits[i] - max_l);
        sum_e += p[i];
    }
    float inv_sum = 1.0f / (sum_e > 1e-30f ? sum_e : 1e-30f);
    for (int i = 0; i < Q4_N_EXPERTS; i++) p[i] *= inv_sum;

    /* Natural top-max(m_rank, 32) indices from raw logits for tau-lock, nat_s8, delta, and top-32 CECAR bound */
    int nat_need = (m_rank > 32) ? m_rank : 32;
    uint8_t used_nat[Q4_N_EXPERTS];
    memset(used_nat, 0, sizeof(used_nat));
    int nat_top[Q4_N_EXPERTS];
    for (int r = 0; r < nat_need; r++) {
        int best = -1;
        float bv = -1e30f;
        for (int i = 0; i < Q4_N_EXPERTS; i++) {
            if (!used_nat[i] && raw_logits[i] > bv) { bv = raw_logits[i]; best = i; }
        }
        nat_top[r] = best;
        if (best >= 0) used_nat[best] = 1;
    }

    float z_top32 = (nat_top[31] >= 0) ? raw_logits[nat_top[31]] : -1e30f;
    uint8_t in_nat_k[Q4_N_EXPERTS];
    memset(in_nat_k, 0, sizeof(in_nat_k));
    for (int r = 0; r < act_k; r++) if (nat_top[r] >= 0) in_nat_k[nat_top[r]] = 1;

    float nat_s8 = 0.0f;
    for (int r = 0; r < Q4_TOP_K; r++) {
        if (nat_top[r] >= 0) nat_s8 += p[nat_top[r]];
    }
    if (nat_s8 < 1e-12f) nat_s8 = 1e-12f;

    float delta = raw_logits[nat_top[0]] - raw_logits[nat_top[m_rank - 1]];
    if (delta < 0.0f) delta = 0.0f;

    /* 2. Lock unconditional natural top-tau */
    uint8_t picked[Q4_N_EXPERTS];
    memset(picked, 0, sizeof(picked));
    int sel_k = 0;
    for (int r = 0; r < tau; r++) {
        int e = nat_top[r];
        out_idx[sel_k] = e;
        out_is_nat_tau[sel_k] = 1;
        picked[e] = 1;
        sel_k++;
    }

    /* 3. Fill remaining slots tau..act_k-1 (CECAR bonus / MoE-Spec tail RAM-only) */
    int min_k = cfg ? cfg->ace_min_k : 5;
    if (min_k < tau) min_k = tau;
    if (min_k > act_k) min_k = act_k;

    int tail_ram_only = (cfg && cfg->spec_tail_ram_only && B >= 4 && tok_pos_in_batch >= 3);
    if (tail_ram_only && is_resident) {
        int n_res_avail = 0;
        for (int i = 0; i < Q4_N_EXPERTS; i++) {
            if (!picked[i] && is_resident[i] && raw_logits[i] >= z_top32) n_res_avail++;
        }
        if (sel_k + n_res_avail < min_k) tail_ram_only = 0; /* safety fallback */
    }

    int use_cecar = (cfg && cfg->cecar_enable && is_resident != NULL);
    float alpha = cfg ? cfg->cecar_alpha : 0.15f;

    while (sel_k < act_k) {
        int best = -1;
        float best_score = -1e30f;
        for (int i = 0; i < Q4_N_EXPERTS; i++) {
            if (picked[i]) continue;
            if (tail_ram_only && is_resident && (!is_resident[i] || raw_logits[i] < z_top32)) continue;
            float sc = raw_logits[i];
            if (use_cecar && is_resident[i] && raw_logits[i] >= z_top32) {
                float f_norm = freq ? ((float)freq[i] * (1.0f / 255.0f)) : 0.5f;
                sc += delta * alpha * (0.5f + 0.5f * f_norm);
            }
            if (sc > best_score) { best_score = sc; best = i; }
        }
        if (best < 0) break;
        out_idx[sel_k] = best;
        out_is_nat_tau[sel_k] = 0;
        picked[best] = 1;
        sel_k++;
    }

    /* 4. ACE dual-threshold tail pruning (non-resident tail slots only, preserving >= min_k) */
    if (cfg && cfg->ace_enable && sel_k > min_k) {
        float imp[Q4_TOP_K];
        float imp_sum = 0.0f;
        for (int r = 0; r < sel_k; r++) {
            int e = out_idx[r];
            float mul = (ace && ace->loaded) ? (ace->gsp[layer][e] * ace->rcr[layer][e]) : 1.0f;
            imp[r] = p[e] * mul;
            imp_sum += imp[r];
        }
        float imp_mean = imp_sum / (float)sel_k;
        float thr = cfg->ace_thresh;

        int keep[Q4_TOP_K];
        int n_keep = 0;
        for (int r = 0; r < sel_k; r++) {
            int e = out_idx[r];
            int drop = 0;
            if (!out_is_nat_tau[r] && (sel_k - (r - n_keep)) > min_k) {
                int cold = (!is_resident || !is_resident[e]);
                if (cold && p[e] < thr && imp[r] < thr * imp_mean) drop = 1;
            }
            if (!drop) keep[n_keep++] = r;
        }
        if (n_keep < sel_k) {
            int new_idx[Q4_TOP_K], new_tau[Q4_TOP_K];
            float new_imp[Q4_TOP_K];
            for (int r = 0; r < n_keep; r++) {
                new_idx[r] = out_idx[keep[r]];
                new_tau[r] = out_is_nat_tau[keep[r]];
                new_imp[r] = imp[keep[r]];
            }
            for (int r = 0; r < n_keep; r++) {
                out_idx[r] = new_idx[r];
                out_is_nat_tau[r] = new_tau[r];
                imp[r] = new_imp[r];
            }
            sel_k = n_keep;
        }
        /* Relative-importance tail pruning (sweeps k_eff smoothly to 5.0-5.5 with Eq. 4) */
        if (cfg->ace_rel_thresh > 0.0f && sel_k > min_k) {
            float cut = cfg->ace_rel_thresh * imp_mean;
            while (sel_k > min_k) {
                int worst = -1;
                float worst_eff = 1e30f;
                for (int r = 0; r < sel_k; r++) {
                    if (out_is_nat_tau[r]) continue;
                    if (imp[r] >= cut) continue;
                    int cold = (!is_resident || !is_resident[out_idx[r]]);
                    float eff = cold ? (imp[r] * 0.85f) : imp[r];
                    if (eff < worst_eff) { worst_eff = eff; worst = r; }
                }
                if (worst < 0) break;
                for (int r = worst; r + 1 < sel_k; r++) {
                    out_idx[r]        = out_idx[r + 1];
                    out_is_nat_tau[r] = out_is_nat_tau[r + 1];
                    imp[r]            = imp[r + 1];
                }
                sel_k--;
            }
        }
    }

    /* 5. Final combination weights strictly from UNMODIFIED p[e] + EMNLP Eq. 4 calibration */
    int any_swapped = 0;
    float sum_sr = 0.0f;
    for (int r = 0; r < sel_k; r++) {
        sum_sr += p[out_idx[r]];
        if (!in_nat_k[out_idx[r]]) any_swapped = 1;
    }
    if (sum_sr < 1e-12f) sum_sr = 1e-12f;

    int eq4_mode = cfg ? cfg->eq4_enable : -1;
    int use_eq4 = (eq4_mode == 1) || (eq4_mode < 0 && (sel_k < Q4_TOP_K || any_swapped));
    /* Eq. 4: (p_i / sum_Sr) * (sum_Sr / sum_S8) = p_i / nat_s8 */
    float denom = use_eq4 ? nat_s8 : sum_sr;
    for (int r = 0; r < sel_k; r++) out_w[r] = p[out_idx[r]] / denom;
    *out_k = sel_k;
}

/* Enforce per-layer max_ufs_miss cap across a batch of B tokens.
 * Drops lowest-weight non-tau cold misses beyond cap, leaving at least 1 expert per token. */
static inline int q4_route_apply_miss_cap(
    int B,
    const uint8_t is_resident[Q4_N_EXPERTS],
    int max_ufs_miss,
    int use_eq4,
    const float nat_s8[Q4_TOP_K], /* unused size note: pass length B */
    int tok_idx[][Q4_TOP_K],
    float tok_w[][Q4_TOP_K],
    int tok_k[],
    int tok_is_tau[][Q4_TOP_K]
) {
    if (max_ufs_miss <= 0 || !is_resident) return 0;
    float exp_score[Q4_N_EXPERTS];
    uint8_t exp_is_tau[Q4_N_EXPERTS];
    uint8_t exp_seen[Q4_N_EXPERTS];
    memset(exp_score, 0, sizeof(exp_score));
    memset(exp_is_tau, 0, sizeof(exp_is_tau));
    memset(exp_seen, 0, sizeof(exp_seen));

    int miss_list[Q4_N_EXPERTS];
    int n_miss = 0;
    for (int b = 0; b < B; b++) {
        for (int r = 0; r < tok_k[b]; r++) {
            int e = tok_idx[b][r];
            if (is_resident[e]) continue;
            if (!exp_seen[e]) { exp_seen[e] = 1; miss_list[n_miss++] = e; }
            exp_score[e] += tok_w[b][r];
            if (tok_is_tau[b][r]) exp_is_tau[e] = 1;
        }
    }
    if (n_miss <= max_ufs_miss) return 0;

    uint8_t dropped[Q4_N_EXPERTS];
    memset(dropped, 0, sizeof(dropped));
    int n_drop = 0;
    while (n_miss - n_drop > max_ufs_miss) {
        int worst_e = -1;
        float worst_sc = 1e30f;
        for (int i = 0; i < n_miss; i++) {
            int e = miss_list[i];
            if (dropped[e] || exp_is_tau[e]) continue;
            if (exp_score[e] < worst_sc) { worst_sc = exp_score[e]; worst_e = e; }
        }
        if (worst_e < 0) break; /* remaining misses are all top-tau protected */
        dropped[worst_e] = 1;
        n_drop++;
    }
    if (n_drop == 0) return 0;

    for (int b = 0; b < B; b++) {
        int nk = 0;
        float sum_sr = 0.0f;
        for (int r = 0; r < tok_k[b]; r++) {
            int e = tok_idx[b][r];
            if (dropped[e] && (tok_k[b] - (r - nk)) > 1) continue;
            tok_idx[b][nk]    = e;
            tok_w[b][nk]      = tok_w[b][r];
            tok_is_tau[b][nk] = tok_is_tau[b][r];
            sum_sr += tok_w[b][nk];
            nk++;
        }
        if (nk < tok_k[b] && !use_eq4 && sum_sr > 1e-12f) {
            for (int r = 0; r < nk; r++) tok_w[b][r] /= sum_sr;
        }
        (void)nat_s8; /* tok_w already scaled by 1/nat_s8 when use_eq4 != 0 */
        tok_k[b] = nk;
    }
    return n_drop;
}

/* EVICT dynamic M contraction for DFlash2 speculative decoding. */
static inline int q4_evict_choose_m(
    int max_m,
    float ema_accept,
    float last_min_top1_prob,
    int last_round_unique_misses,
    const q4_routing_cfg_t *cfg
) {
    int cur_m = 3;
    if (ema_accept >= 0.90f && max_m >= 6) cur_m = 6;
    else if (ema_accept >= 0.85f && max_m >= 5) cur_m = 5;
    else if (ema_accept >= 0.68f && max_m >= 4) cur_m = 4;
    if (cur_m > max_m) cur_m = max_m;

    if (cfg && cfg->evict_enable && ema_accept < 0.65f) {
        if (last_min_top1_prob > 0.0f && last_min_top1_prob < cfg->evict_prob_thresh) {
            cur_m = (last_min_top1_prob < cfg->evict_prob_thresh * 0.55f) ? 2 : 3;
            if (cur_m > max_m) cur_m = max_m;
        }
        if (cfg->evict_miss_thresh > 0 && last_round_unique_misses > cfg->evict_miss_thresh) {
            cur_m = 2;
        }
    }
    if (cur_m < 2) cur_m = 2;
    return cur_m;
}

#endif /* QWEN4_ROUTING_H */
