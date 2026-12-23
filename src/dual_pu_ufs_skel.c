/* Standalone Hexagon v79 HVX-128B DRAM bandwidth probe skeleton for Gate 1 & 2.
 * Separate from src/qwen4_skel.c (which must remain untouched per AGENTS.md).
 *
 * Build (WSL2):
 *   clang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b \
 *     -mhvx-ieee-fp -O3 -fPIC -ffreestanding -fno-builtin -Wall -Wextra \
 *     -c src/dual_pu_ufs_skel.c -o build/dual_pu_ufs_skel.o
 *   ld.lld -shared -T src/hexagon_skel.lds -soname libdual_pu_ufs_skel.so \
 *     -o build/libdual_pu_ufs_skel.so build/dual_pu_ufs_skel.o
 *   llvm-objdump -d build/dual_pu_ufs_skel.o | grep -E "memw\(r29|vmem\(r29"  # expect 0 spills
 */
#include <stddef.h>
#include <stdint.h>

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union {
    remote_buf buf;
    remote_handle h;
    remote_handle64 h64;
    remote_dma_handle dma;
} remote_arg;

#define REMOTE_SCALARS_METHOD(sc) (((sc) >> 24) & 0x1f)

typedef struct {
    char     name[16];
    uint8_t  tcb_partition;
    uint8_t  affinity;
    uint16_t priority;
    uint8_t  asid_flags;
    uint8_t  bus_priority;
    uint16_t timetest_id;
    uint32_t stack_size;
    void    *stack_addr;
    uint16_t detachstate;
    uint16_t pad;
} qurt_thread_attr_t;

static inline void bw_attr_init(qurt_thread_attr_t *a) {
    a->name[0] = 0; a->tcb_partition = 0; a->affinity = 0; a->priority = 0xfe;
    a->asid_flags = 0; a->bus_priority = 0xff; a->timetest_id = 0xfffe;
    a->stack_size = 0; a->stack_addr = 0; a->detachstate = 0; a->pad = 0;
}

extern int HAP_power_set(void *ctx, void *req) __attribute__((weak));
extern int qurt_thread_create(unsigned int *tid, qurt_thread_attr_t *attr, void (*entry)(void *), void *arg) __attribute__((weak));
extern int qurt_thread_join(unsigned int tid, int *status) __attribute__((weak));
extern void qurt_thread_exit(int status) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));

typedef int32_t hvx_v32i __attribute__((__vector_size__(128), __aligned__(128)));

typedef struct {
    uint32_t type;
    uint32_t payload[32];
} hap_power_req_t;

static int g_pwr_ctx = 1;

static int boost_cdsp_turbo(void) {
    if (!HAP_power_set) return -1;
    hap_power_req_t req;
    for (int i = 0; i < 32; i++) req.payload[i] = 0;
    req.type = 4; /* HAP_power_set_HVX */
    req.payload[0] = 1;
    (void)HAP_power_set(&g_pwr_ctx, &req);

    for (int i = 0; i < 32; i++) req.payload[i] = 0;
    req.type = 8; /* HAP_power_set_DCVS_v3 */
    uint8_t *p = (uint8_t *)req.payload;
    p[0] = 1; p[1] = 0;
    *(uint32_t *)(p + 4) = 2; /* PERFORMANCE_MODE */
    p[8] = 1;
    *(uint32_t *)(p + 12) = 0x100;
    *(uint32_t *)(p + 16) = 0x100;
    *(uint32_t *)(p + 20) = 0x100;
    p[24] = 1;
    *(uint32_t *)(p + 28) = 0x100;
    *(uint32_t *)(p + 32) = 0x100;
    *(uint32_t *)(p + 36) = 0x100;
    return HAP_power_set(&g_pwr_ctx, &req);
}

typedef struct {
    const uint8_t *w_buf;
    size_t start_vec;
    size_t end_vec;
    uint32_t iters;
    int32_t sink;
} bw_job_t;

static uint8_t g_worker_stacks[6][16384] __attribute__((aligned(128)));

/* Streaming HVX-128B read + vrmpybusv loop over >= 64 MB buffer to defeat L2/VTCM. */
static void bw_run_slice(bw_job_t *j) {
    if (qurt_hvx_lock) qurt_hvx_lock(2);
    const hvx_v32i *vp = (const hvx_v32i *)j->w_buf;
    const hvx_v32i xvec = __builtin_HEXAGON_V6_lvsplatw_128B(0x01010101);
    const hvx_v32i mask0f = __builtin_HEXAGON_V6_lvsplatw_128B(0x0f0f0f0f);
    hvx_v32i acc = __builtin_HEXAGON_V6_vd0_128B();

    for (uint32_t it = 0; it < j->iters; it++) {
        for (size_t i = j->start_vec; i < j->end_vec; i++) {
            hvx_v32i w = vp[i];
            hvx_v32i lo = __builtin_HEXAGON_V6_vand_128B(w, mask0f);
            acc = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc, lo, xvec);
        }
    }
    int32_t tmp[32] __attribute__((aligned(128)));
    *(hvx_v32i *)tmp = acc;
    int32_t s = 0;
    for (int k = 0; k < 32; k++) s += tmp[k];
    j->sink = s;
    if (qurt_hvx_unlock) qurt_hvx_unlock();
}

static void bw_worker_entry(void *arg) {
    bw_run_slice((bw_job_t *)arg);
    if (qurt_thread_exit) qurt_thread_exit(0);
}

int dual_pu_ufs_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    (void)h;
    uint32_t method = REMOTE_SCALARS_METHOD(sc);
    if (method == 0) return 0; /* open */
    if (method == 1) return 0; /* close */

    /* method 2: init/boost -> out[0]=dcvs_rc */
    if (method == 2) {
        int32_t *out = (int32_t *)pra[0].buf.pv;
        out[0] = boost_cdsp_turbo();
        return 0;
    }

    /* method 3: stream DRAM BW
     * in[0]: uint32_t params[4] = { n_threads (1..6), iters, reserved, reserved }
     * in[1]: uint8_t  w_buf[N_BYTES] (multiple of 128)
     * out[0]: uint64_t ticks[2] = { xo_ticks_19p2mhz, bytes_read }
     */
    if (method == 3) {
        const uint32_t *params = (const uint32_t *)pra[0].buf.pv;
        const uint8_t *w_buf = (const uint8_t *)pra[1].buf.pv;
        size_t n_bytes = pra[1].buf.nLen;
        uint64_t *out = (uint64_t *)pra[2].buf.pv;

        uint32_t nt = params[0];
        uint32_t iters = params[1];
        if (nt < 1) nt = 1;
        if (nt > 6) nt = 6;
        if (iters < 1) iters = 1;

        size_t n_vecs = n_bytes / 128u;
        bw_job_t jobs[6];
        unsigned int tids[6];

        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        for (uint32_t i = 0; i < nt; i++) {
            jobs[i].w_buf = w_buf;
            jobs[i].start_vec = (n_vecs * i) / nt;
            jobs[i].end_vec = (n_vecs * (i + 1)) / nt;
            jobs[i].iters = iters;
            jobs[i].sink = 0;
        }
        if (nt > 1 && qurt_thread_create && qurt_thread_join) {
            for (uint32_t i = 1; i < nt; i++) {
                qurt_thread_attr_t attr;
                bw_attr_init(&attr);
                attr.stack_addr = g_worker_stacks[i];
                attr.stack_size = sizeof(g_worker_stacks[i]);
                qurt_thread_create(&tids[i], &attr, bw_worker_entry, &jobs[i]);
            }
            bw_run_slice(&jobs[0]);
            for (uint32_t i = 1; i < nt; i++) {
                int st = 0;
                qurt_thread_join(tids[i], &st);
            }
        } else {
            bw_run_slice(&jobs[0]);
        }
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        out[0] = (t1 >= t0) ? (t1 - t0) : 0;
        out[1] = (uint64_t)n_vecs * 128ULL * (uint64_t)iters;
        return 0;
    }

    return -1;
}
