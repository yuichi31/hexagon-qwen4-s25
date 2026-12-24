/* Golden verification & self-test harness for Planar Q2_g32 (W2-SEQ, 0.983 MB/exp).
 *
 * Usage:
 *   test_q2_golden --self-test
 *   test_q2_golden <q2_slab.bin> <x_in.bin> <y_ref.bin> [--gen-ref]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/qwen4_q2_g32.h"

static void ref_q2_proj_fp32(const uint8_t *proj, int M, int K, const float *x, int B, float *y) {
    for (int t = 0; t < B; t++) {
        const float *xt = x + (size_t)t * (size_t)K;
        for (int r = 0; r < M; r++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                acc += (double)q4_q2_unpack_one(proj, M, K, r, k) * (double)xt[k];
            }
            y[(size_t)t * (size_t)M + (size_t)r] = (float)acc;
        }
    }
}

static void ref_q2_expert_fp32(const uint8_t *slab, const float *x, int B, float *y) {
    float g[6 * 512], u[6 * 512];
    ref_q2_proj_fp32(slab, 512, 2048, x, B, g);
    ref_q2_proj_fp32(slab + Q4_Q2_PROJ_BYTES, 512, 2048, x, B, u);
    for (int i = 0; i < B * 512; i++) g[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
    ref_q2_proj_fp32(slab + 2u * Q4_Q2_PROJ_BYTES, 2048, 512, g, B, y);
}

static int run_self_test(void) {
    uint8_t *slab = (uint8_t *)calloc(1, Q4_Q2_SLAB_BYTES);
    float *x = (float *)malloc(6 * 2048 * sizeof(float));
    float *y_got = (float *)malloc(6 * 2048 * sizeof(float));
    float *y_ref = (float *)malloc(6 * 2048 * sizeof(float));
    if (!slab || !x || !y_got || !y_ref) return 1;

    uint32_t rng = 0x24681357u;
    for (int p = 0; p < 3; p++) {
        uint8_t *proj = slab + (size_t)p * Q4_Q2_PROJ_BYTES;
        for (size_t i = 0; i < Q4_Q2_PROJ_W2; i++) {
            rng = rng * 1664525u + 1013904223u;
            proj[i] = (uint8_t)(rng >> 24);
        }
        uint16_t *sp = (uint16_t *)(proj + Q4_Q2_PROJ_W2);
        for (size_t i = 0; i < Q4_Q2_PROJ_S / 2; i++) sp[i] = q4_q2_f32_to_bf16(0.02f);
    }
    for (int i = 0; i < 6 * 2048; i++) {
        rng = rng * 1664525u + 1013904223u;
        x[i] = ((float)(int32_t)(rng >> 16) / 32768.0f) * 0.5f;
    }

    int ms[3] = { 1, 3, 6 };
    int ok = 1;
    for (int ti = 0; ti < 3; ti++) {
        int B = ms[ti];
        ref_q2_expert_fp32(slab, x, B, y_ref);
        q4_q2_expert_batch_cpu(slab, x, B, y_got);
        double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0;
        float max_e = 0.0f;
        for (int i = 0; i < B * 2048; i++) {
            float g = y_got[i], r = y_ref[i];
            float e = fabsf(g - r);
            if (e > max_e) max_e = e;
            dot += (double)g * (double)r;
            ng  += (double)g * (double)g;
            nr  += (double)r * (double)r;
            err2 += (double)e * (double)e;
        }
        double cos_sim = dot / (sqrt(ng * nr) + 1e-30);
        double sqnr = 10.0 * log10((nr + 1e-30) / (err2 + 1e-30));
        int pass = (cos_sim > 0.9999 && max_e < 0.05f);
        if (!pass) ok = 0;
        printf("[Q2_g32 B=%d] max_abs_err=%.6f cos=%.7f sqnr=%.2f dB -> %s\n",
               B, max_e, cos_sim, sqnr, pass ? "PASS" : "FAIL");
    }

    free(slab); free(x); free(y_got); free(y_ref);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--self-test") == 0) return run_self_test();
    if (argc < 4) {
        fprintf(stderr, "Usage: %s --self-test\n   or: %s <q2_slab.bin> <x_in.bin> <y_ref.bin> [--gen-ref]\n", argv[0], argv[0]);
        return 1;
    }
    int gen_ref = (argc >= 5 && strcmp(argv[4], "--gen-ref") == 0);
    FILE *fs = fopen(argv[1], "rb");
    FILE *fx = fopen(argv[2], "rb");
    if (!fs || !fx) { perror("fopen"); return 2; }
    uint8_t *slab = (uint8_t *)malloc(Q4_Q2_SLAB_BYTES);
    float *x_in = (float *)malloc(6 * 2048 * sizeof(float));
    float *y_got = (float *)malloc(6 * 2048 * sizeof(float));
    float *y_ref = (float *)malloc(6 * 2048 * sizeof(float));
    if (fread(slab, 1, Q4_Q2_SLAB_BYTES, fs) != Q4_Q2_SLAB_BYTES ||
        fread(x_in, sizeof(float), 6 * 2048, fx) != 6 * 2048) {
        fprintf(stderr, "Short read\n"); return 3;
    }
    fclose(fs); fclose(fx);

    if (gen_ref) {
        q4_q2_expert_batch_cpu(slab, x_in, 6, y_got);
        FILE *fy = fopen(argv[3], "wb");
        if (!fy) { perror("fopen y_ref"); return 4; }
        fwrite(y_got, sizeof(float), 6 * 2048, fy);
        fclose(fy);
        printf("Wrote %s\n", argv[3]);
        free(slab); free(x_in); free(y_got); free(y_ref);
        return 0;
    }

    FILE *fy = fopen(argv[3], "rb");
    if (!fy || fread(y_ref, sizeof(float), 6 * 2048, fy) != 6 * 2048) { fprintf(stderr, "Bad y_ref\n"); return 5; }
    fclose(fy);
    int ms[3] = { 1, 3, 6 };
    int ok = 1;
    for (int ti = 0; ti < 3; ti++) {
        int B = ms[ti];
        q4_q2_expert_batch_cpu(slab, x_in, B, y_got);
        double dot = 0.0, ng = 0.0, nr = 0.0;
        float max_e = 0.0f;
        for (int i = 0; i < B * 2048; i++) {
            float g = y_got[i], r = y_ref[i];
            float e = fabsf(g - r);
            if (e > max_e) max_e = e;
            dot += (double)g * (double)r;
            ng  += (double)g * (double)g;
            nr  += (double)r * (double)r;
        }
        double cos_sim = dot / (sqrt(ng * nr) + 1e-30);
        int pass = (cos_sim > 0.9999);
        if (!pass) ok = 0;
        printf("[Q2_g32 B=%d] max_abs_err=%.6f cos=%.7f -> %s\n", B, max_e, cos_sim, pass ? "PASS" : "FAIL");
    }
    free(slab); free(x_in); free(y_got); free(y_ref);
    return ok ? 0 : 1;
}
