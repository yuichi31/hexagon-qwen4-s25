/* Gate 1 & 2 Combined Probe: CDSP caps + Solo vs Concurrent Dual-PU DRAM + UFS O_DIRECT BW.
 *
 * Build (WSL2 Android NDK r27+):
 *   aarch64-linux-android35-clang -O3 -march=armv8.4-a+fp16+i8mm+dotprod+bf16 \
 *     -Wall -Wextra src/dual_pu_ufs_bench.c -lm -ldl -pthread -o build/dual_pu_ufs_bench
 *
 * Run on S25+ (NEVER set LD_LIBRARY_PATH=/vendor/lib64):
 *   ADSP_LIBRARY_PATH="/data/local/tmp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp" \
 *     /data/local/tmp/dual_pu_ufs_bench --duration 5
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CDSP_DOMAIN_ID 3
#define DSPRPC_GET_DSP_INFO 2
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union { remote_buf buf; remote_handle h; remote_handle64 h64; remote_dma_handle dma; } remote_arg;
typedef struct { uint32_t domain; uint32_t attribute_ID; uint32_t capability; } remote_dsp_cap_t;
struct remote_rpc_control_unsigned_module { int domain; int enable; };

#define REMOTE_SCALARS_MAKEX(a,m,i,o,ni,no) \
    ((((uint32_t)(a)&7)<<29)|(((uint32_t)(m)&0x1f)<<24)|(((uint32_t)(i)&0xff)<<16)| \
     (((uint32_t)(o)&0xff)<<8)|(((uint32_t)(ni)&0xf)<<4)|((uint32_t)(no)&0xf))
#define REMOTE_SCALARS_MAKE(m,i,o) REMOTE_SCALARS_MAKEX(0,m,i,o,0,0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    void *lib;
    int (*h_invoke)(remote_handle64, uint32_t, remote_arg *);
    remote_handle64 handle;
    uint8_t *w_buf;
    size_t w_bytes;
    uint32_t *params;
    uint64_t *ticks;
    int ok;
} npu_ctx_t;

typedef struct {
    pthread_barrier_t *bar;
    volatile int *stop;
    double duration_s;
    /* CPU */
    const uint8_t *cpu_buf;
    size_t cpu_sz;
    int cpu_threads;
    uint64_t cpu_bytes;
    /* NPU */
    npu_ctx_t *npu;
    uint64_t npu_bytes;
    double npu_dsp_s;
    /* UFS */
    const char *ufs_path;
    size_t ufs_chunk;
    int ufs_threads;
    uint64_t ufs_bytes;
} bench_shared_t;

static volatile uint64_t g_cpu_tot_bytes = 0;

typedef struct {
    const uint8_t *buf;
    size_t sz;
    volatile int *stop;
    pthread_barrier_t *bar;
} cpu_thr_t;

static void *cpu_bw_thread(void *arg) {
    cpu_thr_t *c = (cpu_thr_t *)arg;
    if (c->bar) pthread_barrier_wait(c->bar);
    const uint64_t *p = (const uint64_t *)c->buf;
    size_t n = c->sz / sizeof(uint64_t);
    uint64_t local_bytes = 0, sink = 0;
    while (!(*c->stop)) {
        for (size_t i = 0; i < n; i += 8) {
            sink += p[i] + p[i + 2] + p[i + 4] + p[i + 6];
        }
        local_bytes += (uint64_t)c->sz;
    }
    __sync_fetch_and_add(&g_cpu_tot_bytes, local_bytes);
    if (sink == 0x12345678ULL) printf(" ");
    return NULL;
}

static void *npu_bw_thread(void *arg) {
    bench_shared_t *s = (bench_shared_t *)arg;
    if (s->bar) pthread_barrier_wait(s->bar);
    if (!s->npu || !s->npu->ok) return NULL;
    s->npu->params[0] = 6;
    s->npu->params[1] = 2; /* 2 * 64 MB = 128 MB per RPC */
    remote_arg ra[3] = {
        { .buf = { s->npu->params, 16 } },
        { .buf = { s->npu->w_buf, s->npu->w_bytes } },
        { .buf = { s->npu->ticks, 16 } },
    };
    uint64_t tot_bytes = 0;
    uint64_t tot_ticks = 0;
    while (!(*s->stop)) {
        if (s->npu->h_invoke(s->npu->handle, REMOTE_SCALARS_MAKE(3, 2, 1), ra) != 0) break;
        tot_ticks += s->npu->ticks[0];
        tot_bytes += s->npu->ticks[1];
    }
    s->npu_bytes = tot_bytes;
    s->npu_dsp_s = (double)tot_ticks / 19.2e6;
    return NULL;
}

static volatile uint64_t g_ufs_tot_bytes = 0;

typedef struct {
    int fd;
    size_t fsz;
    size_t chunk;
    int tid;
    volatile int *stop;
    pthread_barrier_t *bar;
} ufs_thr_t;

static void *ufs_bw_thread(void *arg) {
    ufs_thr_t *u = (ufs_thr_t *)arg;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, u->chunk) != 0) return NULL;
    if (u->bar) pthread_barrier_wait(u->bar);
    size_t nblk = u->fsz / u->chunk;
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)(u->tid + 1) * 1315423911ULL);
    uint64_t local_bytes = 0;
    while (!(*u->stop) && nblk > 0) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        off_t off = (off_t)((seed % nblk) * u->chunk);
        ssize_t r = pread(u->fd, buf, u->chunk, off);
        if (r > 0) local_bytes += (uint64_t)r;
    }
    __sync_fetch_and_add(&g_ufs_tot_bytes, local_bytes);
    free(buf);
    return NULL;
}

static void print_cdsp_caps(void *lib) {
    int (*handle_ctrl)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_handle_control");
    if (!handle_ctrl) return;
    struct { uint32_t id; const char *name; } attrs[] = {
        { 0, "DOMAIN_SUPPORT" }, { 1, "UNSIGNED_PD_SUPPORT" },
        { 3, "HVX_SUPPORT_128B" }, { 4, "VTCM_PAGE" },
        { 5, "VTCM_COUNT" }, { 6, "ARCH_VER" },
        { 7, "HMX_SUPPORT_DEPTH" }, { 8, "HMX_SUPPORT_SPATIAL" },
    };
    printf("=== CDSP CAPABILITIES ===\n");
    for (size_t i = 0; i < sizeof(attrs) / sizeof(attrs[0]); i++) {
        remote_dsp_cap_t c = { CDSP_DOMAIN_ID, attrs[i].id, 0 };
        int rc = handle_ctrl(DSPRPC_GET_DSP_INFO, &c, sizeof(c));
        printf("  %-22s rc=0x%08x val=%u (0x%x)\n", attrs[i].name, (unsigned)rc, c.capability, c.capability);
    }
    printf("\n");
}

static int ensure_test_file(const char *path, size_t mb) {
    if (access(path, R_OK) == 0) return 0;
    printf("Creating %zu MB UFS test file: %s\n", mb, path);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("open ufs test file"); return -1; }
    size_t blk = 4 * 1024 * 1024;
    uint8_t *buf = malloc(blk);
    for (size_t i = 0; i < blk; i++) buf[i] = (uint8_t)(i * 31 + 7);
    for (size_t off = 0; off < mb * 1024 * 1024; off += blk) {
        if (write(fd, buf, blk) != (ssize_t)blk) { perror("write"); free(buf); close(fd); return -1; }
    }
    fsync(fd);
    posix_fadvise(fd, 0, (off_t)(mb * 1024 * 1024), POSIX_FADV_DONTNEED);
    free(buf);
    close(fd);
    return 0;
}

static double run_cpu_phase(const uint8_t *buf, size_t sz, int nt, double dur) {
    volatile int stop = 0;
    g_cpu_tot_bytes = 0;
    pthread_t th[16];
    cpu_thr_t ct[16];
    for (int i = 0; i < nt; i++) {
        ct[i] = (cpu_thr_t){ buf, sz, &stop, NULL };
        pthread_create(&th[i], NULL, cpu_bw_thread, &ct[i]);
    }
    double t0 = now_s();
    usleep((useconds_t)(dur * 1e6));
    stop = 1;
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    double dt = now_s() - t0;
    return (g_cpu_tot_bytes / 1e9) / dt;
}

static double run_ufs_phase(const char *path, size_t chunk, int nt, double dur) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { printf("  UFS open(%s, O_DIRECT) failed: %s\n", path, strerror(errno)); return 0.0; }
    off_t fsz = lseek(fd, 0, SEEK_END);
    volatile int stop = 0;
    g_ufs_tot_bytes = 0;
    pthread_t th[16];
    ufs_thr_t ut[16];
    for (int i = 0; i < nt; i++) {
        ut[i] = (ufs_thr_t){ fd, (size_t)fsz, chunk, i, &stop, NULL };
        pthread_create(&th[i], NULL, ufs_bw_thread, &ut[i]);
    }
    double t0 = now_s();
    usleep((useconds_t)(dur * 1e6));
    stop = 1;
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    double dt = now_s() - t0;
    close(fd);
    return (g_ufs_tot_bytes / 1e9) / dt;
}

int main(int argc, char **argv) {
    double dur = 5.0;
    const char *ufs_path = "/data/local/tmp/dual_pu_ufs_test.bin";
    int keep = 0;
    size_t ufs_mb = 512;
    size_t expert_kb = 1152; /* Profile A-3b default; also test 1536 and 1728 */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) dur = atof(argv[++i]);
        else if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) { ufs_path = argv[++i]; keep = 1; }
        else if (strcmp(argv[i], "--size-mb") == 0 && i + 1 < argc) ufs_mb = (size_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--expert-kb") == 0 && i + 1 < argc) expert_kb = (size_t)strtoul(argv[++i], NULL, 10);
    }

    npu_ctx_t npu;
    memset(&npu, 0, sizeof(npu));
    npu.lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (npu.lib) {
        print_cdsp_caps(npu.lib);
        int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(npu.lib, "remote_session_control");
        int (*h_open)(const char *, remote_handle64 *) = dlsym(npu.lib, "remote_handle64_open");
        npu.h_invoke = dlsym(npu.lib, "remote_handle64_invoke");
        void (*rpcmem_init)(void) = dlsym(npu.lib, "rpcmem_init");
        void *(*rpcmem_alloc)(int, uint32_t, int) = dlsym(npu.lib, "rpcmem_alloc");
        struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
        if (sess_ctrl && h_open && npu.h_invoke && rpcmem_init && rpcmem_alloc &&
            sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) == 0 &&
            h_open("file:///libdual_pu_ufs_skel.so?dual_pu_ufs_skel_handle_invoke&_modver=1.0&_dom=cdsp", &npu.handle) == 0) {
            rpcmem_init();
            npu.w_bytes = 64ULL * 1024 * 1024;
            npu.w_buf = rpcmem_alloc(25, 1, (int)npu.w_bytes);
            npu.params = rpcmem_alloc(25, 1, 64);
            npu.ticks = rpcmem_alloc(25, 1, 64);
            if (npu.w_buf && npu.params && npu.ticks) {
                memset(npu.w_buf, 0x3c, npu.w_bytes);
                int32_t init_out[4] = { 0 };
                remote_arg ia[1] = { { .buf = { init_out, sizeof(init_out) } } };
                npu.h_invoke(npu.handle, REMOTE_SCALARS_MAKE(2, 0, 1), ia);
                printf("NPU skeleton loaded (DCVS_v3 rc=0x%x, 64 MB rpcmem buffer)\n\n", (unsigned)init_out[0]);
                npu.ok = 1;
            }
        } else {
            printf("WARN: libdual_pu_ufs_skel.so not loaded; running CPU + UFS phases only.\n\n");
        }
    }

    size_t cpu_sz = 128ULL * 1024 * 1024;
    uint8_t *cpu_buf = NULL;
    if (posix_memalign((void **)&cpu_buf, 64, cpu_sz) != 0) return 1;
    memset(cpu_buf, 0x55, cpu_sz);

    if (ensure_test_file(ufs_path, ufs_mb) != 0) return 2;

    printf("=== PHASE A: SOLO CPU DRAM BW (6t, 128 MB, %.1fs) ===\n", dur);
    double solo_cpu = run_cpu_phase(cpu_buf, cpu_sz, 6, dur);
    printf("  Solo CPU DRAM BW: %.2f GB/s\n\n", solo_cpu);

    double solo_npu = 0.0;
    if (npu.ok) {
        printf("=== PHASE B: SOLO HEXAGON v79 HVX DRAM BW (6 HVX, 64 MB, %.1fs) ===\n", dur);
        volatile int stop = 0;
        bench_shared_t sh = { 0 };
        sh.stop = &stop; sh.npu = &npu;
        pthread_t nt;
        pthread_create(&nt, NULL, npu_bw_thread, &sh);
        usleep((useconds_t)(dur * 1e6));
        stop = 1;
        pthread_join(nt, NULL);
        solo_npu = (sh.npu_bytes / 1e9) / (sh.npu_dsp_s > 0 ? sh.npu_dsp_s : dur);
        printf("  Solo NPU DRAM BW: %.2f GB/s (%.2f GB in %.2fs DSP time)\n\n",
               solo_npu, sh.npu_bytes / 1e9, sh.npu_dsp_s);
    }

    printf("=== PHASE C: SOLO UFS 4.0 O_DIRECT (%zu KB chunk, QD=4, %.1fs) ===\n", expert_kb, dur);
    double solo_ufs = run_ufs_phase(ufs_path, expert_kb * 1024, 4, dur);
    printf("  Solo UFS O_DIRECT BW: %.2f GB/s\n\n", solo_ufs);

    printf("=== PHASE D: CONCURRENT DUAL-PU (CPU 6t + NPU 6 HVX) + UFS O_DIRECT (QD=4, %.1fs) ===\n", dur);
    int fd_ufs = open(ufs_path, O_RDONLY | O_DIRECT);
    off_t fsz = (fd_ufs >= 0) ? lseek(fd_ufs, 0, SEEK_END) : 0;
    int total_threads = 6 + 4 + (npu.ok ? 1 : 0);
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)total_threads);
    volatile int stop = 0;
    g_cpu_tot_bytes = 0;
    g_ufs_tot_bytes = 0;

    pthread_t cth[6], uth[4], nth;
    cpu_thr_t ct[6];
    ufs_thr_t ut[4];
    bench_shared_t sh = { 0 };
    sh.bar = &bar; sh.stop = &stop; sh.npu = &npu;

    for (int i = 0; i < 6; i++) {
        ct[i] = (cpu_thr_t){ cpu_buf, cpu_sz, &stop, &bar };
        pthread_create(&cth[i], NULL, cpu_bw_thread, &ct[i]);
    }
    for (int i = 0; i < 4; i++) {
        ut[i] = (ufs_thr_t){ fd_ufs, (size_t)fsz, expert_kb * 1024, i, &stop, &bar };
        pthread_create(&uth[i], NULL, ufs_bw_thread, &ut[i]);
    }
    if (npu.ok) pthread_create(&nth, NULL, npu_bw_thread, &sh);

    double t0 = now_s();
    usleep((useconds_t)(dur * 1e6));
    stop = 1;
    for (int i = 0; i < 6; i++) pthread_join(cth[i], NULL);
    for (int i = 0; i < 4; i++) pthread_join(uth[i], NULL);
    if (npu.ok) pthread_join(nth, NULL);
    double dt = now_s() - t0;
    if (fd_ufs >= 0) close(fd_ufs);
    pthread_barrier_destroy(&bar);

    double conc_cpu = (g_cpu_tot_bytes / 1e9) / dt;
    double conc_npu = npu.ok ? (sh.npu_bytes / 1e9) / dt : 0.0;
    double conc_ufs = (g_ufs_tot_bytes / 1e9) / dt;
    double conc_dram = conc_cpu + conc_npu;
    double ufs_deg = (solo_ufs > 0.0) ? (100.0 * (solo_ufs - conc_ufs) / solo_ufs) : 0.0;

    printf("  Conc CPU DRAM:   %.2f GB/s\n", conc_cpu);
    printf("  Conc NPU DRAM:   %.2f GB/s\n", conc_npu);
    printf("  Conc Total DRAM: %.2f GB/s (Gate 1 target: >= 46.0 GB/s -> %s)\n",
           conc_dram, conc_dram >= 46.0 ? "PASS" : "CHECK");
    printf("  Conc UFS O_DIR:  %.2f GB/s (degradation vs solo: %.1f%%, Gate 2 target: >= 2.5 GB/s -> %s)\n",
           conc_ufs, ufs_deg, conc_ufs >= 2.5 ? "PASS" : "CHECK");

    if (!keep) unlink(ufs_path);
    free(cpu_buf);
    if (npu.lib) dlclose(npu.lib);
    return 0;
}
