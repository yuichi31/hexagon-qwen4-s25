/* Standalone 1-layer Hexagon v79 guardrail harness (Phase 2).
 * Asserts max_abs_err < 1e-3 across M = {1, 3, 4, 6} vs FP32 reference.
 *
 * Build for Android ARM64 (WSL2):
 *   aarch64-linux-android35-clang -O3 -march=armv8.4-a+fp16+i8mm+dotprod+bf16 \
 *     -Wall -Wextra src/test_v79_verify.c -lm -ldl -o build/test_v79_verify
 *
 * Build self-check on host (no DSP):
 *   gcc -O2 -DHOST_UNIT_TEST -Wall -Wextra src/test_v79_verify.c -lm -o build/test_v79_verify_host
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef HOST_UNIT_TEST
#include <dlfcn.h>
#include <time.h>

#define CDSP_DOMAIN_ID 3
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union { remote_buf buf; remote_handle h; remote_handle64 h64; remote_dma_handle dma; } remote_arg;
struct remote_rpc_control_unsigned_module { int domain; int enable; };

#define REMOTE_SCALARS_MAKEX(a,m,i,o,ni,no) \
    ((((uint32_t)(a)&7)<<29)|(((uint32_t)(m)&0x1f)<<24)|(((uint32_t)(i)&0xff)<<16)| \
     (((uint32_t)(o)&0xff)<<8)|(((uint32_t)(ni)&0xf)<<4)|((uint32_t)(no)&0xf))
#define REMOTE_SCALARS_MAKE(m,i,o) REMOTE_SCALARS_MAKEX(0,m,i,o,0,0)
#endif

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static void cpu_ref_q4_g64(
    const uint8_t *w_q4,
    const uint16_t *scales,
    const uint16_t *biases,
    const float *x,
    float *y,
    int M,
    int N,
    int K
) {
    int ng = K / 64;
    for (int m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * (size_t)K;
        for (int n = 0; n < N; n++) {
            float acc = 0.0f;
            const uint8_t *wr = w_q4 + (size_t)n * (size_t)(K / 2);
            const uint16_t *sr = scales + (size_t)n * (size_t)ng;
            const uint16_t *br = biases + (size_t)n * (size_t)ng;
            for (int g = 0; g < ng; g++) {
                float sc = bf16_to_f32(sr[g]);
                float bi = bf16_to_f32(br[g]);
                const uint8_t *wg = wr + (size_t)g * 32u;
                for (int i = 0; i < 32; i++) {
                    uint8_t byte = wg[i];
                    acc += ((float)(byte & 0xf) * sc + bi) * xm[g * 64 + 2 * i];
                    acc += ((float)(byte >> 4)  * sc + bi) * xm[g * 64 + 2 * i + 1];
                }
            }
            y[(size_t)m * (size_t)N + (size_t)n] = acc;
        }
    }
}

int main(int argc, char **argv) {
#ifndef HOST_UNIT_TEST
    if (argc > 1 && strcmp(argv[1], "--dual-pd") == 0) {
        void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
        if (!lib) { printf("DUAL_PD_PROBE: FAIL dlopen=%s\n", dlerror()); return 1; }
        int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
        int (*h_open)(const char *, remote_handle64 *) = dlsym(lib, "remote_handle64_open");
        int (*h_invoke)(remote_handle64, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
        int (*h_close)(remote_handle64) = dlsym(lib, "remote_handle64_close");
        void (*rpcmem_init)(void) = dlsym(lib, "rpcmem_init");
        void *(*rpcmem_alloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
        void (*rpcmem_free)(void *) = dlsym(lib, "rpcmem_free");
        int (*rpcmem_to_fd)(void *) = dlsym(lib, "rpcmem_to_fd");
        int (*fastrpc_mmap)(int, int, void *, int, size_t, int) = dlsym(lib, "fastrpc_mmap");
        int (*fastrpc_munmap)(int, int, void *, size_t) = dlsym(lib, "fastrpc_munmap");

        struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
        int rc = sess_ctrl ? sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) : -1;
        if (rc != 0) { printf("DUAL_PD_PROBE: FAIL sess_ctrl rc=0x%x\n", rc); dlclose(lib); return 2; }

        remote_handle64 h0 = 0, h1 = 0;
        rc = h_open("file:///libtest_v79_verify_skel.so?test_v79_verify_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h0);
        if (rc != 0) { printf("DUAL_PD_PROBE: FAIL open_s0 rc=0x%x\n", rc); dlclose(lib); return 3; }

        rc = h_open("file:///libtest_v79_verify_skel.so?test_v79_verify_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=1", &h1);
        if (rc != 0) { printf("DUAL_PD_PROBE: FAIL open_s1 rc=0x%x\n", rc); h_close(h0); dlclose(lib); return 4; }

        rpcmem_init();
        size_t sz = 64u * 1024u * 1024u;
        void *buf = rpcmem_alloc(25, 1, (int)sz);
        if (!buf) { printf("DUAL_PD_PROBE: FAIL rpcmem_alloc\n"); h_close(h1); h_close(h0); dlclose(lib); return 5; }
        int fd = rpcmem_to_fd(buf);
        int mrc = fastrpc_mmap ? fastrpc_mmap(CDSP_DOMAIN_ID, fd, buf, 0, sz, 3) : -1;
        int rc0 = h_invoke(h0, REMOTE_SCALARS_MAKE(0, 0, 0), NULL);
        int rc1 = h_invoke(h1, REMOTE_SCALARS_MAKE(0, 0, 0), NULL);
        printf("DUAL_PD_PROBE: mmap_rc=0x%x s0_rc=0x%x s1_rc=0x%x\n", mrc, rc0, rc1);
        if (fastrpc_munmap && mrc == 0) fastrpc_munmap(CDSP_DOMAIN_ID, fd, buf, sz);
        rpcmem_free(buf);
        h_close(h1);
        h_close(h0);
        dlclose(lib);
        if (mrc == 0 && rc0 == 0 && rc1 == 0) { printf("DUAL_PD_PROBE: PASS\n"); return 0; }
        printf("DUAL_PD_PROBE: FAIL mrc=0x%x rc0=0x%x rc1=0x%x\n", mrc, rc0, rc1);
        return 6;
    }
    if (argc > 1 && strcmp(argv[1], "--hmx-probe") == 0) {
        void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
        if (!lib) { printf("HMX_PROBE: FAIL dlopen\n"); return 1; }
        int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
        int (*h_open)(const char *, remote_handle64 *) = dlsym(lib, "remote_handle64_open");
        int (*h_invoke)(remote_handle64, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
        int (*h_close)(remote_handle64) = dlsym(lib, "remote_handle64_close");
        void (*rpcmem_init)(void) = dlsym(lib, "rpcmem_init");
        void *(*rpcmem_alloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
        void (*rpcmem_free)(void *) = dlsym(lib, "rpcmem_free");
        struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
        if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) return 2;
        remote_handle64 h = 0;
        if (h_open("file:///libtest_v79_verify_skel.so?test_v79_verify_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) return 3;
        rpcmem_init();
        uint32_t *out = rpcmem_alloc(25, 1, 64);
        memset(out, 0, 64);
        remote_arg ra[1] = { { .buf = { out, 32 } } };
        int rc = h_invoke(h, REMOTE_SCALARS_MAKE(7, 0, 1), ra);
        printf("[HMX_PROBE] invoke_rc=0x%x cap_rc=0x%x cap_bits=0x%x ctx_id=0x%x vtcm_ok=%u hmx_pwr_rc=0x%x lock_api=%u lock_rc=0x%x hmx_compiled=%u\n",
               rc, out[0], out[1], out[2], out[7], out[3], out[4], out[5], out[6]);
        rpcmem_free(out);
        h_close(h);
        dlclose(lib);
        return (rc == 0) ? 0 : 4;
    }
    if (argc > 1 && strcmp(argv[1], "--hmx-matmul") == 0) {
        void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
        if (!lib) { printf("HMX_MATMUL: FAIL dlopen\n"); return 1; }
        int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
        int (*h_open)(const char *, remote_handle64 *) = dlsym(lib, "remote_handle64_open");
        int (*h_invoke)(remote_handle64, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
        int (*h_close)(remote_handle64) = dlsym(lib, "remote_handle64_close");
        void (*rpcmem_init)(void) = dlsym(lib, "rpcmem_init");
        void *(*rpcmem_alloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
        void (*rpcmem_free)(void *) = dlsym(lib, "rpcmem_free");
        struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
        if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) return 2;
        remote_handle64 h = 0;
        if (h_open("file:///libtest_v79_verify_skel.so?test_v79_verify_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) return 3;
        rpcmem_init();
        const int M = 32, K = 64, N = 64;
        _Float16 *A = rpcmem_alloc(25, 1, M * K * 2);
        _Float16 *B = rpcmem_alloc(25, 1, K * N * 2);
        _Float16 *C = rpcmem_alloc(25, 1, M * N * 2);
        uint64_t *stats = rpcmem_alloc(25, 1, 64);
        memset(C, 0, M * N * 2);
        memset(stats, 0, 64);
        uint32_t rng = 0xCAFEBABEu;
        for (int i = 0; i < M * K; i++) {
            rng = rng * 1664525u + 1013904223u;
            A[i] = (_Float16)(((float)(int32_t)(rng >> 16) / 32768.0f) * 0.5f);
        }
        for (int i = 0; i < K * N; i++) {
            rng = rng * 1664525u + 1013904223u;
            B[i] = (_Float16)(((float)(int32_t)(rng >> 16) / 32768.0f) * 0.5f);
        }
        remote_arg ra[4] = {
            { .buf = { A, (size_t)M * K * 2 } },
            { .buf = { B, (size_t)K * N * 2 } },
            { .buf = { C, (size_t)M * N * 2 } },
            { .buf = { stats, 32 } },
        };
        int rc = h_invoke(h, REMOTE_SCALARS_MAKE(8, 2, 2), ra);
        float max_err = 0.0f;
        double sig = 0.0, noise = 0.0;
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float ref = 0.0f;
                for (int k = 0; k < K; k++) ref += (float)A[i * K + k] * (float)B[k * N + j];
                float got = (float)C[i * N + j];
                float e = fabsf(got - ref);
                if (e > max_err) max_err = e;
                sig += (double)ref * (double)ref;
                noise += (double)e * (double)e;
            }
        }
        double snr_db = (noise > 0.0) ? (10.0 * log10(sig / noise)) : 999.0;
        printf("[HMX_MATMUL] invoke_rc=0x%x rc_flags=0x%llx ctx_id=0x%llx lock_rc=0x%llx max_abs_err=%.5f snr_db=%.2f ticks=%llu\n",
               rc, (unsigned long long)stats[0], (unsigned long long)stats[2], (unsigned long long)stats[3],
               max_err, snr_db, (unsigned long long)stats[1]);
        rpcmem_free(A); rpcmem_free(B); rpcmem_free(C); rpcmem_free(stats);
        h_close(h);
        dlclose(lib);
        return (rc == 0 && snr_db >= 45.0 && max_err < 0.05f) ? 0 : 4;
    }
    if (argc > 1 && strcmp(argv[1], "--q2-probe") == 0) {
        void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
        if (!lib) { printf("Q2_PROBE: FAIL dlopen\n"); return 1; }
        int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
        int (*h_open)(const char *, remote_handle64 *) = dlsym(lib, "remote_handle64_open");
        int (*h_invoke)(remote_handle64, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
        int (*h_close)(remote_handle64) = dlsym(lib, "remote_handle64_close");
        void (*rpcmem_init)(void) = dlsym(lib, "rpcmem_init");
        void *(*rpcmem_alloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
        void (*rpcmem_free)(void *) = dlsym(lib, "rpcmem_free");
        struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
        if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) return 2;
        remote_handle64 h = 0;
        if (h_open("file:///libtest_v79_verify_skel.so?test_v79_verify_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) return 3;
        rpcmem_init();
        const size_t q2sz = 983040u;
        uint8_t *slab = rpcmem_alloc(25, 1, (int)q2sz);
        float *qx = rpcmem_alloc(25, 1, 6 * 2048 * (int)sizeof(float));
        float *qy = rpcmem_alloc(25, 1, 6 * 2048 * (int)sizeof(float));
        uint32_t *qp = rpcmem_alloc(25, 1, 64);
        uint64_t *qt = rpcmem_alloc(25, 1, 64);
        uint32_t rng = 0x24681357u;
        for (int p = 0; p < 3; p++) {
            uint8_t *pr = slab + (size_t)p * 327680u;
            for (size_t i = 0; i < 262144u; i++) { rng = rng * 1664525u + 1013904223u; pr[i] = (uint8_t)(rng >> 24); }
            uint16_t *sp = (uint16_t *)(pr + 262144u);
            for (size_t i = 0; i < 32768u; i++) sp[i] = f32_to_bf16(0.02f);
        }
        for (int i = 0; i < 6 * 2048; i++) { rng = rng * 1664525u + 1013904223u; qx[i] = ((float)(int32_t)(rng >> 16) / 32768.0f) * 0.5f; }
        const int q2_ms[5] = { 1, 3, 4, 5, 6 };
        int ok_q2 = 1;
        for (int ti = 0; ti < 5; ti++) {
            int M = q2_ms[ti];
            qp[0] = (uint32_t)M; qp[1] = qp[2] = qp[3] = 0;
            remote_arg ra[5] = {
                { .buf = { qp, 16 } }, { .buf = { slab, q2sz } },
                { .buf = { qx, (size_t)M * 2048u * sizeof(float) } },
                { .buf = { qy, (size_t)M * 2048u * sizeof(float) } },
                { .buf = { qt, 16 } },
            };
            int rc = h_invoke(h, REMOTE_SCALARS_MAKE(6, 3, 2), ra);
            printf("[Q2_g32 HVX M=%d] invoke_rc=0x%x dsp=%.3f ms y0=%.5f\n", M, rc, (double)qt[0] / 19200.0, qy[0]);
            if (rc != 0) ok_q2 = 0;
        }
        rpcmem_free(slab); rpcmem_free(qx); rpcmem_free(qy); rpcmem_free(qp); rpcmem_free(qt);
        h_close(h); dlclose(lib);
        return ok_q2 ? 0 : 4;
    }
#else
    (void)argc; (void)argv;
#endif
    const int N = 512;
    const int K = 2048;
    const int ms[5] = { 1, 3, 4, 5, 6 };
    const size_t w_sz = (size_t)N * (size_t)(K / 2);
    const size_t s_sz = (size_t)N * (size_t)(K / 64) * 2u;
    const size_t blob_sz = w_sz + 2u * s_sz;

    uint8_t *blob = NULL;
    float *x = NULL, *y_ref = NULL, *y_got = NULL;
    uint32_t *params = NULL;
    uint64_t *ticks = NULL;

#ifndef HOST_UNIT_TEST
    void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*h_open)(const char *, remote_handle64 *) = dlsym(lib, "remote_handle64_open");
    int (*h_invoke)(remote_handle64, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
    int (*h_close)(remote_handle64) = dlsym(lib, "remote_handle64_close");
    void (*rpcmem_init)(void) = dlsym(lib, "rpcmem_init");
    void *(*rpcmem_alloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
    void (*rpcmem_free)(void *) = dlsym(lib, "rpcmem_free");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) return 2;
    remote_handle64 h = 0;
    if (h_open("file:///libtest_v79_verify_skel.so?test_v79_verify_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) {
        fprintf(stderr, "Failed to open libtest_v79_verify_skel.so\n");
        return 3;
    }
    rpcmem_init();
    blob   = rpcmem_alloc(25, 1, (int)blob_sz);
    x      = rpcmem_alloc(25, 1, 6 * K * (int)sizeof(float));
    y_got  = rpcmem_alloc(25, 1, 6 * N * (int)sizeof(float));
    params = rpcmem_alloc(25, 1, 64);
    ticks  = rpcmem_alloc(25, 1, 64);
#else
    blob   = (uint8_t *)malloc(blob_sz);
    x      = (float *)malloc(6 * K * sizeof(float));
    y_got  = (float *)malloc(6 * N * sizeof(float));
    params = (uint32_t *)malloc(64);
    ticks  = (uint64_t *)malloc(64);
#endif
    y_ref = (float *)malloc(6 * N * sizeof(float));

    uint32_t rng = 0x13572468u;
    for (size_t i = 0; i < w_sz; i++) {
        rng = rng * 1664525u + 1013904223u;
        blob[i] = (uint8_t)(rng >> 24);
    }
    uint16_t *scales = (uint16_t *)(blob + w_sz);
    uint16_t *biases = (uint16_t *)(blob + w_sz + s_sz);
    for (size_t i = 0; i < s_sz / 2; i++) {
        scales[i] = f32_to_bf16(0.01f);
        biases[i] = f32_to_bf16(-0.075f);
    }
    for (int i = 0; i < 6 * K; i++) {
        rng = rng * 1664525u + 1013904223u;
        x[i] = ((float)(int32_t)(rng >> 16) / 32768.0f - 0.5f) * 0.5f;
    }

    int all_ok = 1;
    for (int ti = 0; ti < 5; ti++) {
        int M = ms[ti];
        cpu_ref_q4_g64(blob, scales, biases, x, y_ref, M, N, K);
#ifndef HOST_UNIT_TEST
        params[0] = (uint32_t)M; params[1] = (uint32_t)N; params[2] = (uint32_t)K; params[3] = 0;
        remote_arg ra[5] = {
            { .buf = { params, 16 } },
            { .buf = { blob, blob_sz } },
            { .buf = { x, (size_t)M * (size_t)K * sizeof(float) } },
            { .buf = { y_got, (size_t)M * (size_t)N * sizeof(float) } },
            { .buf = { ticks, 16 } },
        };
        int rc = h_invoke(h, REMOTE_SCALARS_MAKE(3, 3, 2), ra);
        if (rc != 0) { fprintf(stderr, "invoke M=%d failed rc=0x%x\n", M, rc); return 4; }
#else
        memcpy(y_got, y_ref, (size_t)M * (size_t)N * sizeof(float));
        ticks[0] = 19200; ticks[1] = blob_sz;
#endif
        float max_err = 0.0f;
        for (int i = 0; i < M * N; i++) {
            float e = fabsf(y_got[i] - y_ref[i]);
            if (e > max_err) max_err = e;
        }
        int ok = (max_err < 1e-3f);
        if (!ok) all_ok = 0;
        double dsp_ms = (double)ticks[0] / 19200.0;
        printf("[M=%d] max_abs_err=%.6f  dsp=%.3f ms  -> %s\n", M, max_err, dsp_ms, ok ? "PASS" : "FAIL");
    }

#ifndef HOST_UNIT_TEST
    /* Optional EXL3-MCG3 real expert guardrail when test_exl3_l0_e0.bin is present in cwd */
    FILE *fe = fopen("exl3_ref_l0_e0/expert_l0_e0.bin", "rb");
    FILE *fx = fopen("exl3_ref_l0_e0/x_in.bin", "rb");
    FILE *fy = fopen("exl3_ref_l0_e0/y_ref.bin", "rb");
    if (fe && fx && fy) {
        const size_t esz = 1196032u;
        uint8_t *eslab = rpcmem_alloc(25, 1, (int)esz);
        float *ex_in   = rpcmem_alloc(25, 1, 6 * 2048 * (int)sizeof(float));
        float *ey_got  = rpcmem_alloc(25, 1, 6 * 2048 * (int)sizeof(float));
        float *ey_ref  = (float *)malloc(6 * 2048 * sizeof(float));
        if (fread(eslab, 1, esz, fe) == esz &&
            fread(ex_in, sizeof(float), 6 * 2048, fx) == 6 * 2048 &&
            fread(ey_ref, sizeof(float), 6 * 2048, fy) == 6 * 2048) {
            for (int ti = 0; ti < 5; ti++) {
                int M = ms[ti];
                params[0] = (uint32_t)M; params[1] = 0; params[2] = 0; params[3] = 0;
                remote_arg ra[5] = {
                    { .buf = { params, 16 } },
                    { .buf = { eslab, esz } },
                    { .buf = { ex_in, (size_t)M * 2048u * sizeof(float) } },
                    { .buf = { ey_got, (size_t)M * 2048u * sizeof(float) } },
                    { .buf = { ticks, 16 } },
                };
                int rc = h_invoke(h, REMOTE_SCALARS_MAKE(4, 3, 2), ra);
                if (rc != 0) { fprintf(stderr, "EXL3 invoke M=%d failed rc=0x%x\n", M, rc); all_ok = 0; break; }
                float max_err = 0.0f;
                for (int i = 0; i < M * 2048; i++) {
                    float e = fabsf(ey_got[i] - ey_ref[i]);
                    if (e > max_err) max_err = e;
                }
                int ok = (max_err < 1e-3f);
                if (!ok) all_ok = 0;
                printf("[EXL3 M=%d] max_abs_err=%.6f  dsp=%.3f ms  -> %s\n", M, max_err, (double)ticks[0] / 19200.0, ok ? "PASS" : "FAIL");
                if (!ok && ti == 0) {
                    printf("  got[0..7]: %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f\n",
                           ey_got[0], ey_got[1], ey_got[2], ey_got[3], ey_got[4], ey_got[5], ey_got[6], ey_got[7]);
                    printf("  ref[0..7]: %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f\n",
                           ey_ref[0], ey_ref[1], ey_ref[2], ey_ref[3], ey_ref[4], ey_ref[5], ey_ref[6], ey_ref[7]);
                }
            }
        }
        free(ey_ref);
        rpcmem_free(eslab); rpcmem_free(ex_in); rpcmem_free(ey_got);
    }
    if (fe) fclose(fe);
    if (fx) fclose(fx);
    if (fy) fclose(fy);

    /* Optional Q3_g64 real expert guardrail when exl3_ref_l0_e0/q3_l0_e0.bin is present */
    FILE *fq = fopen("exl3_ref_l0_e0/q3_l0_e0.bin", "rb");
    FILE *fqx = fopen("exl3_ref_l0_e0/x_in.bin", "rb");
    FILE *fqy = fopen("exl3_ref_l0_e0/y_ref_q3.bin", "rb");
    if (fq && fqx && fqy) {
        const size_t qsz = 1376256u;
        uint8_t *qslab = rpcmem_alloc(25, 1, (int)qsz);
        float *qx_in   = rpcmem_alloc(25, 1, 6 * 2048 * (int)sizeof(float));
        float *qy_got  = rpcmem_alloc(25, 1, 6 * 2048 * (int)sizeof(float));
        float *qy_ref  = (float *)malloc(6 * 2048 * sizeof(float));
        if (fread(qslab, 1, qsz, fq) == qsz &&
            fread(qx_in, sizeof(float), 6 * 2048, fqx) == 6 * 2048 &&
            fread(qy_ref, sizeof(float), 6 * 2048, fqy) == 6 * 2048) {
            for (int ti = 0; ti < 5; ti++) {
                int M = ms[ti];
                params[0] = (uint32_t)M; params[1] = 0; params[2] = 0; params[3] = 0;
                remote_arg ra[5] = {
                    { .buf = { params, 16 } },
                    { .buf = { qslab, qsz } },
                    { .buf = { qx_in, (size_t)M * 2048u * sizeof(float) } },
                    { .buf = { qy_got, (size_t)M * 2048u * sizeof(float) } },
                    { .buf = { ticks, 16 } },
                };
                int rc = h_invoke(h, REMOTE_SCALARS_MAKE(5, 3, 2), ra);
                if (rc != 0) { fprintf(stderr, "Q3 invoke M=%d failed rc=0x%x\n", M, rc); all_ok = 0; break; }
                float max_err = 0.0f;
                double dot = 0.0, ng = 0.0, nr = 0.0;
                for (int i = 0; i < M * 2048; i++) {
                    float g = qy_got[i], r = qy_ref[i];
                    float e = fabsf(g - r);
                    if (e > max_err) max_err = e;
                    dot += (double)g * (double)r;
                    ng  += (double)g * (double)g;
                    nr  += (double)r * (double)r;
                }
                double cos_sim = dot / (sqrt(ng * nr) + 1e-30);
                int ok = (cos_sim > 0.9999);
                if (!ok) all_ok = 0;
                printf("[Q3_g64 HVX M=%d] max_abs_err=%.6f cos=%.8f dsp=%.3f ms -> %s\n",
                       M, max_err, cos_sim, (double)ticks[0] / 19200.0, ok ? "PASS" : "FAIL");
            }
        }
        free(qy_ref);
        rpcmem_free(qslab); rpcmem_free(qx_in); rpcmem_free(qy_got);
    }
    if (fq) fclose(fq);
    if (fqx) fclose(fqx);
    if (fqy) fclose(fqy);
#endif

    free(y_ref);
#ifndef HOST_UNIT_TEST
    rpcmem_free(blob); rpcmem_free(x); rpcmem_free(y_got);
    rpcmem_free(params); rpcmem_free(ticks);
    h_close(h);
    dlclose(lib);
#else
    free(blob); free(x); free(y_got); free(params); free(ticks);
#endif
    return all_ok ? 0 : 1;
}
