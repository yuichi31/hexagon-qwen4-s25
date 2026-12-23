/* Offline host unit-test suite covering Phases 1, 2, and 3 headers.
 * Compile & run (Windows MSYS2 MinGW):
 *   C:\msys64\mingw64\bin\gcc.exe -O2 -Wall -Wextra -I src tests/test_offline_suite.c -lm -o build/test_offline_suite.exe
 *   .\build\test_offline_suite.exe
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen4_csv_decode.h"
#include "qwen4_dflash2.h"
#include "qwen4_exl3_mcg3.h"
#include "qwen4_rollback4.h"

/* -------- 1. 4-State Atomic Rollback tests -------- */
static void test_rollback4_replay(void *ctx, int l, const uint16_t *S_base, uint16_t *S_out, int n_acc) {
    (void)ctx; (void)l;
    /* Simple deterministic affine update matching test forward pass: val + step */
    float base = q4_rb_bf16_to_f32(S_base[0]);
    for (int t = 0; t < n_acc; t++) base += (float)(t + 1);
    S_out[0] = q4_rb_f32_to_bf16(base);
}

static void test_rollback4(void) {
    q4_rollback4_t rb;
    assert(q4_rollback4_init_sized(&rb, 2, 2, 16, 8, 8) == 0);
    q4_rb_live_S(&rb, 0)[0] = q4_rb_f32_to_bf16(10.0f);

    /* Case A: Full accept (M=3, k=3) -> 0 ms pointer swap */
    q4_rollback4_begin_round(&rb, 3, 100, 25, 10, 10, 10, 5, 6);
    for (int s = 0; s < 3; s++) {
        q4_rb_spec_S(&rb, 0)[0] = q4_rb_f32_to_bf16(10.0f + (float)((s + 1) * (s + 2) / 2));
        q4_rollback4_record_step(&rb, s, 101 + s, (101 + s) / 4, 11 + s, 11 + s, 11 + s, 100 + s, 5 + s);
    }
    int32_t qp, qb, dp, dl, dh;
    int64_t p1, p2;
    q4_rollback4_commit(&rb, 3, test_rollback4_replay, NULL, &qp, &qb, &dp, &dl, &dh, &p1, &p2);
    assert(fabsf(q4_rb_bf16_to_f32(q4_rb_live_S(&rb, 0)[0]) - 16.0f) < 1e-3f);
    assert(qp == 103 && qb == 25 && dp == 13 && dl == 13 && dh == 13 && p1 == 102 && p2 == 7);
    assert(rb.full_accept_swaps == 1);

    /* Case B: Zero accept (M=4, k=0) -> revert to base */
    q4_rollback4_begin_round(&rb, 4, 103, 25, 13, 13, 13, 102, 7);
    q4_rb_spec_S(&rb, 0)[0] = q4_rb_f32_to_bf16(999.0f);
    q4_rollback4_commit(&rb, 0, test_rollback4_replay, NULL, &qp, &qb, &dp, &dl, &dh, &p1, &p2);
    assert(fabsf(q4_rb_bf16_to_f32(q4_rb_live_S(&rb, 0)[0]) - 16.0f) < 1e-3f);
    assert(qp == 103 && qb == 25 && dp == 13 && p1 == 102 && p2 == 7);
    assert(rb.zero_accept_reverts == 1);

    /* Case C: Partial accept across 4-token QSA block boundary (M=6, k=2) */
    q4_rollback4_begin_round(&rb, 6, 103, 25, 13, 13, 13, 102, 7);
    for (int s = 0; s < 6; s++) {
        q4_rollback4_record_step(&rb, s, 104 + s, (104 + s) / 4, 14 + s, 14 + s, 14 + s, 200 + s, 102 + s);
    }
    q4_rollback4_commit(&rb, 2, test_rollback4_replay, NULL, &qp, &qb, &dp, &dl, &dh, &p1, &p2);
    /* 16 + 1 + 2 = 19 */
    assert(fabsf(q4_rb_bf16_to_f32(q4_rb_live_S(&rb, 0)[0]) - 19.0f) < 1e-3f);
    assert(qp == 105 && qb == 26 && dp == 15 && p1 == 201 && p2 == 103);
    assert(rb.partial_replays == 1);

    q4_rollback4_free(&rb);
    printf("[PASS] test_rollback4 (full swap, zero revert, partial L2 replay & QSA boundary)\n");
}

/* -------- 2. DFlash2 rejection sampling + adaptive M + bilinear selector -------- */
static void test_dflash2(void) {
    q4_dflash2_t df;
    assert(q4_dflash2_init_runtime(&df, 3) == 0);
    assert(df.verify_m == 3);

    /* Adaptive verify width */
    assert(q4_dflash2_choose_verify_m(0, 0.90f, 0) == 3);
    assert(q4_dflash2_choose_verify_m(1, 0.55f, 0) == 4);
    assert(q4_dflash2_choose_verify_m(1, 0.72f, 0) == 5);
    assert(q4_dflash2_choose_verify_m(1, 0.85f, 0) == 6);
    assert(q4_dflash2_choose_verify_m(0, 0.50f, 5) == 5);

    /* Rejection sampling invariants */
    float p[4] = { 0.1f, 0.6f, 0.2f, 0.1f };
    float q[4] = { 0.1f, 0.6f, 0.2f, 0.1f };
    int out = -1;
    assert(q4_dflash2_reject_sample(1, p, q, 4, 1.0f, 0.99f, 0.5f, &out) == 1 && out == 1);
    assert(q4_dflash2_reject_sample(0, p, q, 4, 0.0f, 0.0f, 0.0f, &out) == 0 && out == 1);

    /* Bilinear candidate score */
    float pred[2] = { 1.0f, 2.0f };
    float h_proj[2] = { 3.0f, 4.0f };
    float succ[2] = { 0.5f, 0.25f };
    float sc = q4_dflash2_candidate_score(1.5f, pred, h_proj, succ, 2);
    assert(fabsf(sc - (1.5f + 1.5f + 2.0f)) < 1e-6f);

    /* Tap capture */
    float tap[Q4_DFLASH2_HIDDEN];
    for (int i = 0; i < Q4_DFLASH2_HIDDEN; i++) tap[i] = (float)i;
    q4_dflash2_capture_tap(&df, 23, tap);
    assert(fabsf(df.tap_buf[1 * Q4_DFLASH2_HIDDEN + 7] - 7.0f) < 1e-6f);

    q4_dflash2_free(&df);
    printf("[PASS] test_dflash2 (adaptive M, lossless rejection sampling, candidate selector, taps)\n");
}

/* -------- 3. CSV-Decode certified exact top_k=20 -------- */
typedef struct {
    const float *w;
    int dim;
} dense_rows_t;

static float dense_row_dot(void *uctx, int32_t tid, const float *h, int dim) {
    const dense_rows_t *dr = (const dense_rows_t *)uctx;
    const float *row = dr->w + (size_t)tid * (size_t)dim;
    float s = 0.0f;
    for (int d = 0; d < dim; d++) s += row[d] * h[d];
    return s;
}

static void test_csv_decode(void) {
    const int C = 16, per_c = 16, V = C * per_c, D = 16, K = 20;
    float *w = (float *)malloc((size_t)V * (size_t)D * sizeof(float));
    q4_csv_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vocab_n = V; ctx.dim = D; ctx.n_clusters = C; ctx.eps_acc = 1e-4f;
    ctx.offsets = (uint32_t *)malloc((size_t)(C + 1) * sizeof(uint32_t));
    ctx.token_ids = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    ctx.centroids = (float *)calloc((size_t)C * (size_t)D, sizeof(float));
    ctx.radii = (float *)calloc((size_t)C, sizeof(float));

    uint32_t rng = 42u;
    for (int c = 0; c < C; c++) {
        ctx.offsets[c] = (uint32_t)(c * per_c);
        float center[16];
        for (int d = 0; d < D; d++) {
            rng = rng * 1664525u + 1013904223u;
            center[d] = ((float)(int32_t)(rng >> 16) / 32768.0f - 0.5f) * 6.0f;
            ctx.centroids[c * D + d] = center[d];
        }
        float max_r = 0.0f;
        for (int i = 0; i < per_c; i++) {
            int tid = c * per_c + i;
            ctx.token_ids[tid] = (uint32_t)tid;
            float r2 = 0.0f;
            for (int d = 0; d < D; d++) {
                rng = rng * 1664525u + 1013904223u;
                float noise = ((float)(int32_t)(rng >> 16) / 32768.0f - 0.5f) * 0.2f;
                w[tid * D + d] = center[d] + noise;
                r2 += noise * noise;
            }
            float r = sqrtf(r2);
            if (r > max_r) max_r = r;
        }
        ctx.radii[c] = max_r;
    }
    ctx.offsets[C] = (uint32_t)V;

    dense_rows_t dr = { w, D };
    int total_eval = 0;
    for (int q = 0; q < 10; q++) {
        float h[16];
        for (int d = 0; d < D; d++) {
            rng = rng * 1664525u + 1013904223u;
            h[d] = ((float)(int32_t)(rng >> 16) / 32768.0f - 0.5f) * 2.0f;
        }
        q4_csv_ent_t got[20];
        int eval = 0;
        assert(q4_csv_topk_certified(&ctx, h, K, dense_row_dot, &dr, got, &eval) == K);
        total_eval += eval;

        /* Brute-force exact top-20 check */
        q4_csv_ent_t all[256];
        for (int i = 0; i < V; i++) {
            all[i].id = i;
            all[i].val = dense_row_dot(&dr, i, h, D);
        }
        for (int i = 0; i < K; i++) {
            int best = i;
            for (int j = i + 1; j < V; j++) if (all[j].val > all[best].val) best = j;
            q4_csv_ent_t tmp = all[i]; all[i] = all[best]; all[best] = tmp;
            assert(got[i].id == all[i].id);
            assert(fabsf(got[i].val - all[i].val) < 1e-5f);
        }
    }
    float avg_pruned = 100.0f * (1.0f - ((float)total_eval / (10.0f * (float)V)));
    printf("[PASS] test_csv_decode (10/10 bit-exact top_k=20, avg pruned=%.1f%%)\n", avg_pruned);
    q4_csv_free(&ctx);
    free(w);
}

/* -------- 4. EXL3-MCG3 FWHT-128 & 3-bit unpack -------- */
static void test_exl3_mcg3(void) {
    /* FWHT-128 is a self-inverse involution: H(H(x)) == x */
    float x[128], orig[128];
    for (int i = 0; i < 128; i++) {
        x[i] = sinf((float)i * 0.37f) + 0.25f * cosf((float)i * 0.11f);
        orig[i] = x[i];
    }
    q4_exl3_fwht128_f32(x);
    q4_exl3_fwht128_f32(x);
    float max_err = 0.0f;
    for (int i = 0; i < 128; i++) {
        float e = fabsf(x[i] - orig[i]);
        if (e > max_err) max_err = e;
    }
    assert(max_err < 1e-5f);

    /* 3-bit packed block roundtrip */
    uint8_t vals[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    uint32_t packed = 0;
    for (int i = 0; i < 8; i++) packed |= ((uint32_t)vals[i] << (3 * i));
    uint8_t in3[3] = { (uint8_t)(packed & 0xffu), (uint8_t)((packed >> 8) & 0xffu), (uint8_t)((packed >> 16) & 0xffu) };
    uint8_t out8[8];
    q4_exl3_unpack_3bit_block8(in3, out8);
    for (int i = 0; i < 8; i++) assert(out8[i] == vals[i]);

    /* MCG pair decode determinism + finite bounds */
    float w0, w1, w0b, w1b;
    q4_exl3_mcg_decode_pair(0x5A3Cu, &w0, &w1);
    q4_exl3_mcg_decode_pair(0x5A3Cu, &w0b, &w1b);
    assert(w0 == w0b && w1 == w1b);
    assert(isfinite(w0) && isfinite(w1));

    /* Idle DCVS request builder */
    q4_npu_idle_req_t req;
    q4_npu_build_idle_dcvs_req(&req, 0);
    assert(req.type == 8 && ((uint8_t *)req.payload)[1] == 1);

    printf("[PASS] test_exl3_mcg3 (FWHT-128 err=%.2e, 3-bit unpack, MCG decode, idle DCVS)\n", max_err);
}

int main(void) {
    test_rollback4();
    test_dflash2();
    test_csv_decode();
    test_exl3_mcg3();
    printf("\nALL OFFLINE C UNIT TESTS PASSED.\n");
    return 0;
}
