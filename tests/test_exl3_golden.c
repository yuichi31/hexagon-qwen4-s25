#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../src/qwen4_exl3_mcg3.h"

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
    if (fread(buf, 1, sz, f) != sz) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    *out_sz = sz;
    return buf;
}

int main(void) {
    size_t s_sz, x_sz, y_sz;
    uint8_t *slab = read_all("tests/exl3_ref_l0_e0/expert_l0_e0.bin", &s_sz);
    float *x_in   = (float *)read_all("tests/exl3_ref_l0_e0/x_in.bin", &x_sz);
    float *y_ref  = (float *)read_all("tests/exl3_ref_l0_e0/y_ref.bin", &y_sz);
    float y_got[6 * 2048];
    int bs[3] = { 1, 3, 6 };
    int ok = 1;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const char *tag = "ARM64_FP16";
    const float max_tol = 3e-3f;
    const double min_cos = 0.99999;
#else
    const char *tag = "HOST_SCALAR";
    const float max_tol = 1e-4f;
    const double min_cos = 0.999999;
#endif
    for (int i = 0; i < 3; i++) {
        int B = bs[i];
        q4_exl3_expert_batch_cpu(slab, x_in, B, y_got);
        q4_exl3_expert_batch_cpu(slab, x_in, B, y_got);
        const int iters = 20;
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) {
            q4_exl3_expert_batch_cpu(slab, x_in, B, y_got);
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
        printf("[EXL3 %s B=%d] max_abs_err=%.7f cos=%.8f ms/expert=%.3f -> %s\n",
               tag, B, max_err, cos_sim, ms_per_exp, pass ? "PASS" : "FAIL");
    }
    free(slab); free(x_in); free(y_ref);
    return ok ? 0 : 1;
}
