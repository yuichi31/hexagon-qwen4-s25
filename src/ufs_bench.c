#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* Benchmark UFS 4.0 random 1.5 MB expert reads (O_DIRECT & cached-bypassed pread) */
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    int fd;
    size_t file_size;
    size_t chunk;
    int count;
    int tid;
    uint64_t bytes_read;
} worker_t;

static void *read_worker(void *arg) {
    worker_t *w = (worker_t *)arg;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, w->chunk) != 0) return NULL;
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(w->tid + 1) * 1315423911ULL;
    size_t nblocks = w->file_size / w->chunk;
    uint64_t tot = 0;
    for (int i = 0; i < w->count; i++) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        off_t off = (off_t)((seed % nblocks) * w->chunk);
        ssize_t r = pread(w->fd, buf, w->chunk, off);
        if (r > 0) tot += (uint64_t)r;
    }
    w->bytes_read = tot;
    free(buf);
    return NULL;
}

static void run_bench(const char *path, int use_direct, size_t chunk, int nthreads, int per_thread) {
    int flags = O_RDONLY | (use_direct ? O_DIRECT : 0);
    int fd = open(path, flags);
    if (fd < 0) {
        printf("  open(%s, direct=%d) failed: %s\n", path, use_direct, strerror(errno));
        return;
    }
    off_t fsz = lseek(fd, 0, SEEK_END);
    if (!use_direct) {
        posix_fadvise(fd, 0, fsz, POSIX_FADV_DONTNEED);
    }
    pthread_t th[16];
    worker_t w[16];
    double t0 = now_s();
    for (int i = 0; i < nthreads; i++) {
        w[i] = (worker_t){ fd, (size_t)fsz, chunk, per_thread, i, 0 };
        pthread_create(&th[i], NULL, read_worker, &w[i]);
    }
    uint64_t total = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        total += w[i].bytes_read;
    }
    double dt = now_s() - t0;
    close(fd);
    printf("  direct=%d chunk=%4zuKB threads=%d reads=%3d -> %.1f MB in %.3fs = %.0f MB/s (%.2f ms/expert)\n",
           use_direct, chunk / 1024, nthreads, nthreads * per_thread,
           total / 1e6, dt, (total / 1e6) / dt,
           (dt * 1000.0) / (nthreads * per_thread));
}

static volatile int g_dram_stop = 0;
static volatile uint64_t g_dram_bytes = 0;

typedef struct {
    const uint8_t *buf;
    size_t sz;
    int tid;
} dram_worker_t;

static void *dram_stream_worker(void *arg) {
    dram_worker_t *d = (dram_worker_t *)arg;
    const uint64_t *p = (const uint64_t *)d->buf;
    size_t n = d->sz / sizeof(uint64_t);
    uint64_t sink = 0;
    while (!g_dram_stop) {
        for (size_t i = 0; i < n; i += 8) {
            sink += p[i] + p[i + 4];
        }
        __sync_fetch_and_add(&g_dram_bytes, (uint64_t)d->sz);
    }
    if (sink == 0xdeadbeefULL) printf(" ");
    return NULL;
}

int main(int argc, char **argv) {
    const char *path = "/data/local/tmp/ufs_bench.bin";
    size_t file_mb = 512;
    int dram_threads = 0;
    int keep_file = 0;
    int q3_sweep = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) { path = argv[++i]; keep_file = 1; }
        else if (strcmp(argv[i], "--size-mb") == 0 && i + 1 < argc) file_mb = (size_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--concurrent-dram-threads") == 0 && i + 1 < argc) dram_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--keep") == 0) keep_file = 1;
        else if (strcmp(argv[i], "--q3-sweep") == 0) q3_sweep = 1;
    }

    if (!keep_file || access(path, R_OK) != 0) {
        const size_t FILE_SZ = file_mb * 1024 * 1024;
        printf("Creating %zu MB test file on UFS (%s)...\n", file_mb, path);
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) { perror("create"); return 1; }
        size_t blk = 4 * 1024 * 1024;
        uint8_t *buf = malloc(blk);
        for (size_t i = 0; i < blk; i++) buf[i] = (uint8_t)(i * 31 + 7);
        double tw0 = now_s();
        for (size_t off = 0; off < FILE_SZ; off += blk) {
            buf[0] = (uint8_t)(off >> 22);
            if (write(fd, buf, blk) != (ssize_t)blk) { perror("write"); free(buf); close(fd); return 1; }
        }
        fsync(fd);
        posix_fadvise(fd, 0, FILE_SZ, POSIX_FADV_DONTNEED);
        close(fd);
        free(buf);
        printf("Write+fsync %zu MB in %.2fs (%.0f MB/s)\n\n", file_mb, now_s() - tw0, file_mb / (now_s() - tw0));
    } else {
        printf("Using existing file %s\n\n", path);
    }

    pthread_t dth[16];
    dram_worker_t dw[16];
    uint8_t *dram_buf = NULL;
    size_t dram_sz = 128ULL * 1024 * 1024;
    double dt_dram0 = 0.0;
    if (dram_threads > 0) {
        if (dram_threads > 16) dram_threads = 16;
        if (posix_memalign((void **)&dram_buf, 64, dram_sz) == 0) {
            memset(dram_buf, 0x5a, dram_sz);
            g_dram_stop = 0;
            g_dram_bytes = 0;
            dt_dram0 = now_s();
            for (int i = 0; i < dram_threads; i++) {
                dw[i] = (dram_worker_t){ dram_buf, dram_sz, i };
                pthread_create(&dth[i], NULL, dram_stream_worker, &dw[i]);
            }
            printf("[CONCURRENT] Started %d CPU DRAM streaming threads (128 MB buffer)\n\n", dram_threads);
        }
    }

    if (q3_sweep) {
        const size_t q3_chunk = 1376256u; /* exact Q4_Q3_SLAB_BYTES = 336 * 4096 */
        const int tlist[] = { 1, 2, 3, 4, 6, 8 };
        printf("=== UFS 4.0 Q3_g64 RANDOM EXPERT (1344 KB = 1,376,256 B) QD SWEEP ===\n");
        for (int ti = 0; ti < 6; ti++) {
            int nt = tlist[ti];
            int per_t = 120 / nt;
            if (per_t < 20) per_t = 20;
            run_bench(path, 1, q3_chunk, nt, per_t);
        }
    } else {
    printf("=== UFS 4.0 RANDOM EXPERT (1728 KB = Q4_0 1.77MB) READS ===\n");
    run_bench(path, 1, 1728 * 1024, 1, 48);
    run_bench(path, 1, 1728 * 1024, 4, 24);
    run_bench(path, 1, 1728 * 1024, 8, 12);

    printf("\n=== UFS 4.0 RANDOM EXPERT (1536 KB = B-T 4.0b) READS ===\n");
    run_bench(path, 1, 1536 * 1024, 1, 64);
    run_bench(path, 1, 1536 * 1024, 4, 32);
    run_bench(path, 1, 1536 * 1024, 8, 16);
    run_bench(path, 0, 1536 * 1024, 8, 16);

    printf("\n=== UFS 4.0 RANDOM EXPERT (1152 KB = A-3b 3.0b) READS ===\n");
    run_bench(path, 1, 1152 * 1024, 1, 64);
    run_bench(path, 1, 1152 * 1024, 4, 32);
    run_bench(path, 1, 1152 * 1024, 8, 16);

    printf("\n=== UFS 4.0 RANDOM ENGRAM (4 KB) READS ===\n");
    run_bench(path, 1, 4096, 1, 2000);
    run_bench(path, 1, 4096, 8, 500);
    }

    if (dram_threads > 0 && dram_buf) {
        g_dram_stop = 1;
        for (int i = 0; i < dram_threads; i++) pthread_join(dth[i], NULL);
        double dt_dram = now_s() - dt_dram0;
        printf("\n[CONCURRENT] CPU DRAM streaming avg: %.2f GB/s over %.2fs\n",
               (g_dram_bytes / 1e9) / dt_dram, dt_dram);
        free(dram_buf);
    }

    if (!keep_file) unlink(path);
    return 0;
}
