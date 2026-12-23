#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../src/qwen4_q3_g64.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint8_t *read_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf || fread(buf, 1, sz, f) != sz) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    *out_sz = sz;
    return buf;
}

int main(int argc, char **argv) {
    const char *slab_path = (argc >= 2) ? argv[1] : "tests/exl3_ref_l0_e0/q3_l0_e0.bin";
    const char *x_path    = (argc >= 3) ? argv[2] : "tests/exl3_ref_l0_e0/x_in.bin";
    const char *y_path    = (argc >= 4) ? argv[3] : "tests/exl3_ref_l0_e0/y_ref_q3.bin";
    const int gen_ref     = (argc >= 5 && strcmp(argv[4], "--gen-ref") == 0);

    size_t s_sz, x_sz;
    uint8_t *slab = read_all(slab_path, &s_sz);
    if (s_sz != Q4_Q3_SLAB_BYTES) {
        fprintf(stderr, "Unexpected slab size %zu != %u\n", s_sz, Q4_Q3_SLAB_BYTES);
        return 1;
    }
    float *x_in = (float *)read_all(x_path, &x_sz);
    if (x_sz < 6 * 2048 * sizeof(float)) {
        fprintf(stderr, "x_in too small: %zu\n", x_sz);
        return 1;
    }

    float y_got[6 * 2048];
    if (gen_ref) {
        q4_q3_expert_batch_cpu(slab, x_in, 6, y_got);
        FILE *f = fopen(y_path, "wb");
        if (!f) { perror(y_path); return 1; }
        fwrite(y_got, sizeof(float), 6 * 2048, f);
        fclose(f);
        printf("Generated Q3 FP32 reference: %s (%zu B)\n", y_path, 6 * 2048 * sizeof(float));
        free(slab); free(x_in);
        return 0;
    }

    size_t y_sz;
    float *y_ref = (float *)read_all(y_path, &y_sz);
    int bs[3] = { 1, 3, 6 };
    int ok = 1;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    const char *tag = "ARM64_VUSDOT";
    const float max_tol = 2e-2f;
    const double min_cos = 0.9999;
#else
    const char *tag = "HOST_SCALAR";
    const float max_tol = 1e-4f;
    const double min_cos = 0.999999;
#endif
    for (int i = 0; i < 3; i++) {
        int B = bs[i];
        q4_q3_expert_batch_cpu(slab, x_in, B, y_got);
        q4_q3_expert_batch_cpu(slab, x_in, B, y_got);
        const int iters = 40;
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) {
            q4_q3_expert_batch_cpu(slab, x_in, B, y_got);
        }
        double ms_per_exp = (now_ms() - t0) / (double)iters;

        float max_err = 0.0f;
        double dot = 0.0, ng = 0.0, nr = 0.0;
        for (int j = 0; j < B * 2048; j++) {
            float g = y_got[j], r = y_ref[j];
            float e = fabsf(g - r);
            if (e > max_err) max_err = e;
            dot += (double)g * (double)r;
            ng  += (double)g * (double)g;
            nr  += (double)r * (double)r;
        }
        double cos_sim = dot / (sqrt(ng * nr) + 1e-30);
        int pass = (max_err < max_tol && cos_sim > min_cos);
        if (!pass) ok = 0;
        printf("[Q3_g64 %s B=%d] max_abs_err=%.6f cos=%.8f ms/expert=%.3f -> %s\n",
               tag, B, max_err, cos_sim, ms_per_exp, pass ? "PASS" : "FAIL");
    }
    free(slab); free(x_in); free(y_ref);
    return ok ? 0 : 1;
}
