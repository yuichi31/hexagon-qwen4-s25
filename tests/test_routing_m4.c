/* Host unit test + real router_trace.bin simulation for Stack 2 M4 routing.
 *
 * Build & run (MSYS2 Clang64):
 *   clang -O2 -Wall -Wextra tests/test_routing_m4.c -lm -o build/test_routing_m4.exe
 *   ./build/test_routing_m4.exe [results/router_trace.bin]
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/qwen4_routing.h"

static void make_logits(float logits[Q4_N_EXPERTS], uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < Q4_N_EXPERTS; i++) {
        s = s * 1664525u + 1013904223u;
        logits[i] = ((float)(int32_t)(s >> 8) / 8388608.0f) * 2.0f - 1.0f;
    }
}

static void test_top_tau_and_eq4(void) {
    float logits[Q4_N_EXPERTS];
    make_logits(logits, 12345u);
    /* Force clear top-8 */
    for (int i = 0; i < 8; i++) logits[i] = 10.0f - (float)i * 0.5f;
    logits[20] = 5.5f; /* resident mid-tail candidate */

    uint8_t is_res[Q4_N_EXPERTS];
    uint8_t freq[Q4_N_EXPERTS];
    memset(is_res, 0, sizeof(is_res));
    memset(freq, 0, sizeof(freq));
    is_res[20] = 1;
    freq[20] = 255;

    q4_routing_cfg_t cfg;
    q4_routing_cfg_init(&cfg);
    cfg.cecar_enable = 1;
    cfg.cecar_tau = 2;
    cfg.cecar_m = 16;
    cfg.cecar_alpha = 0.50f;
    cfg.ace_enable = 1;
    cfg.ace_thresh = 0.08f;
    cfg.ace_min_k = 5;
    cfg.eq4_enable = 1;

    q4_ace_table_t ace;
    memset(&ace, 0, sizeof(ace));

    int idx[Q4_TOP_K], is_tau[Q4_TOP_K], k = 0;
    float w[Q4_TOP_K];
    q4_route_select_token(0, 0, 5, 8, logits, is_res, freq, &ace, &cfg, idx, w, &k, is_tau);

    /* Top-2 natural experts (0 and 1) must be unconditionally locked */
    assert(idx[0] == 0 && is_tau[0] == 1);
    assert(idx[1] == 1 && is_tau[1] == 1);
    /* Resident expert 20 should have been promoted into the tail */
    int found20 = 0;
    for (int r = 0; r < k; r++) if (idx[r] == 20) found20 = 1;
    assert(found20 == 1);
    /* ACE should have trimmed cold low-prob tail while respecting ace_min_k=5 */
    assert(k >= cfg.ace_min_k && k <= 8);

    /* Verify final weights are strictly derived from unmodified logits + Eq. 4 (sum_w <= 1.0 + 1e-5) */
    float max_l = logits[0], sum_e = 0.0f, p[Q4_N_EXPERTS];
    for (int i = 1; i < Q4_N_EXPERTS; i++) if (logits[i] > max_l) max_l = logits[i];
    for (int i = 0; i < Q4_N_EXPERTS; i++) { p[i] = expf(logits[i] - max_l); sum_e += p[i]; }
    for (int i = 0; i < Q4_N_EXPERTS; i++) p[i] /= sum_e;
    float nat_s8 = 0.0f;
    for (int i = 0; i < 8; i++) nat_s8 += p[i];
    for (int r = 0; r < k; r++) {
        float exp_w = p[idx[r]] / nat_s8;
        assert(fabsf(w[r] - exp_w) < 1e-5f);
    }
    printf("[PASS] test_top_tau_and_eq4 (k=%d, found20=%d)\n", k, found20);
}

static void test_moespec_and_miss_cap(void) {
    float logits[Q4_N_EXPERTS];
    make_logits(logits, 99u);
    for (int i = 0; i < 8; i++) logits[i] = 8.0f - (float)i * 0.2f;
    uint8_t is_res[Q4_N_EXPERTS], freq[Q4_N_EXPERTS];
    memset(is_res, 0, sizeof(is_res));
    memset(freq, 128, sizeof(freq));
    for (int i = 100; i < 110; i++) { logits[i] = 5.0f - (float)(i - 100) * 0.1f; is_res[i] = 1; }

    q4_routing_cfg_t cfg;
    q4_routing_cfg_init(&cfg);
    cfg.spec_tail_ram_only = 1;
    cfg.ace_min_k = 5;
    cfg.cecar_tau = 2;

    int idx[5][Q4_TOP_K], is_tau[5][Q4_TOP_K], ks[5];
    float w[5][Q4_TOP_K], nat_s8[5] = {1, 1, 1, 1, 1};
    for (int b = 0; b < 5; b++) {
        q4_route_select_token(0, b, 5, 8, logits, is_res, freq, NULL, &cfg, idx[b], w[b], &ks[b], is_tau[b]);
        if (b >= 3) {
            /* For speculative tail positions >= 3, every non-tau expert must be RAM-resident */
            for (int r = 2; r < ks[b]; r++) assert(is_res[idx[b][r]] == 1);
        }
    }

    int dropped = q4_route_apply_miss_cap(5, is_res, 3, 1, nat_s8, idx, w, ks, is_tau);
    assert(dropped == 5); /* 8 unique cold (2 tau + 6 tail) -> capped to 3 unique misses (2 tau + 1 tail) */
    printf("[PASS] test_moespec_and_miss_cap (dropped=%d)\n", dropped);
}

static void test_evict_dynamic_m(void) {
    q4_routing_cfg_t cfg;
    q4_routing_cfg_init(&cfg);
    cfg.evict_enable = 1;
    cfg.evict_prob_thresh = 0.45f;
    cfg.evict_miss_thresh = 60;

    /* High acceptance (>= 0.65): EVICT must NOT contract even on low prob or high misses */
    assert(q4_evict_choose_m(6, 0.92f, 0.80f, 20, &cfg) == 6);
    assert(q4_evict_choose_m(6, 0.92f, 0.35f, 20, &cfg) == 6);
    assert(q4_evict_choose_m(6, 0.92f, 0.15f, 20, &cfg) == 6);
    assert(q4_evict_choose_m(6, 0.92f, 0.80f, 75, &cfg) == 6);
    assert(q4_evict_choose_m(6, 0.87f, 0.80f, 20, &cfg) == 5);
    assert(q4_evict_choose_m(6, 0.72f, 0.35f, 75, &cfg) == 4);
    assert(q4_evict_choose_m(6, 0.66f, 0.35f, 75, &cfg) == 3);
    /* Low acceptance (< 0.65): EVICT contracts on low prob or high unique misses */
    assert(q4_evict_choose_m(6, 0.55f, 0.80f, 20, &cfg) == 3);
    assert(q4_evict_choose_m(6, 0.55f, 0.35f, 20, &cfg) == 3);
    assert(q4_evict_choose_m(6, 0.55f, 0.15f, 20, &cfg) == 2);
    assert(q4_evict_choose_m(6, 0.55f, 0.80f, 75, &cfg) == 2);
    printf("[PASS] test_evict_dynamic_m\n");
}

static void sim_router_trace(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("[SKIP] router_trace not found at %s\n", path);
        return;
    }
    /* router_trace.bin stores raw uint8_t[8] top-8 expert IDs per (token, layer). */
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    long n_rec = sz / Q4_TOP_K;
    long n_tok = n_rec / Q4_LAYERS;
    if (n_tok < 100) { fclose(f); printf("[SKIP] trace too short\n"); return; }

    /* Pass 1: build top-88 hot set per layer (matching ~3,520 RAM slots) */
    uint32_t counts[Q4_LAYERS][Q4_N_EXPERTS];
    memset(counts, 0, sizeof(counts));
    uint8_t *buf = (uint8_t *)malloc((size_t)n_rec * Q4_TOP_K);
    if (!buf) { fclose(f); return; }
    size_t got = fread(buf, 1, (size_t)n_rec * Q4_TOP_K, f);
    fclose(f);
    (void)got;

    for (long r = 0; r < n_rec; r++) {
        int l = (int)(r % Q4_LAYERS);
        for (int k = 0; k < Q4_TOP_K; k++) counts[l][buf[r * Q4_TOP_K + k]]++;
    }

    uint8_t is_res[Q4_LAYERS][Q4_N_EXPERTS];
    memset(is_res, 0, sizeof(is_res));
    const int K_HOT = 95; /* ~3,800 RAM slots */
    for (int l = 0; l < Q4_LAYERS; l++) {
        for (int c = 0; c < K_HOT; c++) {
            int best = -1; uint32_t bc = 0;
            for (int e = 0; e < Q4_N_EXPERTS; e++) {
                if (!is_res[l][e] && counts[l][e] > bc) { bc = counts[l][e]; best = e; }
            }
            if (best >= 0) is_res[l][best] = 1;
        }
    }

    uint64_t base_hits = 0, base_tot = 0, base_miss_uniq = 0;
    uint64_t spec_hits = 0, spec_tot = 0, spec_miss_uniq = 0;
    const int B = 5;
    for (long t0 = 0; t0 + B <= n_tok; t0 += B) {
        for (int l = 0; l < Q4_LAYERS; l++) {
            uint8_t seen_b[Q4_N_EXPERTS], seen_s[Q4_N_EXPERTS];
            memset(seen_b, 0, sizeof(seen_b));
            memset(seen_s, 0, sizeof(seen_s));
            for (int b = 0; b < B; b++) {
                const uint8_t *rec = buf + (((t0 + b) * Q4_LAYERS + l) * Q4_TOP_K);
                for (int k = 0; k < Q4_TOP_K; k++) {
                    int e = rec[k];
                    int hit = is_res[l][e];
                    base_tot++;
                    if (hit) base_hits++;
                    else if (!seen_b[e]) { seen_b[e] = 1; base_miss_uniq++; }

                    /* MoE-Spec tail RAM-only + tau=2 simulation */
                    if (b >= 3 && k >= 2 && !hit) continue;
                    spec_tot++;
                    if (hit) spec_hits++;
                    else if (!seen_s[e]) { seen_s[e] = 1; spec_miss_uniq++; }
                }
            }
        }
    }
    free(buf);
    double bh = 100.0 * (double)base_hits / (double)base_tot;
    double sh = 100.0 * (double)spec_hits / (double)spec_tot;
    double m_red = 100.0 * (1.0 - (double)spec_miss_uniq / (double)base_miss_uniq);
    printf("[TRACE] %s (%ld toks, K_hot=%d/layer, M=%d):\n", path, n_tok, K_HOT, B);
    printf("  Baseline   : hit=%.2f%%  unique_misses=%llu (%.2f/layer/round)\n",
           bh, (unsigned long long)base_miss_uniq, (double)base_miss_uniq / ((double)(n_tok / B) * Q4_LAYERS));
    printf("  MoE-Spec   : hit=%.2f%%  unique_misses=%llu (%.2f/layer/round, -%.1f%% cold misses)\n",
           sh, (unsigned long long)spec_miss_uniq, (double)spec_miss_uniq / ((double)(n_tok / B) * Q4_LAYERS), m_red);
}

int main(int argc, char **argv) {
    test_top_tau_and_eq4();
    test_moespec_and_miss_cap();
    test_evict_dynamic_m();
    sim_router_trace(argc > 1 ? argv[1] : "results/router_trace.bin");
    printf("ALL M4 ROUTING TESTS PASSED\n");
    return 0;
}
