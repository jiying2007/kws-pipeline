#define _POSIX_C_SOURCE 200809L
#include "observer.h"
#include "pcm_ctc.h"
#include "ipu_client.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <inttypes.h>

static uint64_t epoch;
typedef struct {
    observer *q;
    FILE *src;
    unsigned streams;
    atomic_int stop;
    int failed;
    uint64_t max_send;
} feeder;

static int feed(feeder *p) {
    uint64_t total = 0, seq = 0;
    for (unsigned i = 0; i < p->streams; i++) {
        uint32_t len;
        if (!fread(&len, sizeof len, 1, p->src) || !len || len > 960000 ||
            total + len > 2880000) return 1;
        for (unsigned pos = 0; pos < len;) {
            int16_t x[400];
            unsigned n = pos ? 320 : 400;
            if (n > len-pos) n = len-pos;
            if (fread(x, sizeof *x, n, p->src) != n) return 1;
            uint64_t due = epoch + (total+n)*62500;
            struct timespec ts = {due/1000000000, due%1000000000};
            int rc;
            do rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
            while (rc == EINTR);
            if (rc || atomic_load(&p->stop) || !app_alive()) return 1;
            uint64_t start = nanos(CLOCK_MONOTONIC);
            obs_stamp s = {seq++, total/16, due, i, pos+n, pos+n == len, start};
            if (start < due || start-due > 160000000 || obs_send(p->q, s, x, 2*n) != 1) return 1;
            uint64_t elapsed = nanos(CLOCK_MONOTONIC) - start;
            if (elapsed > p->max_send) p->max_send = elapsed;
            total += n;
            pos += n;
        }
    }
    return fgetc(p->src) != EOF || ferror(p->src);
}

static void *produce(void *arg) {
    feeder *p = arg;
    p->failed = feed(p);
    if (p->failed) obs_cut(p->q);
    obs_finish(p->q);
    return NULL;
}

#include "observer_consumer.h"

static int replay(MI_IPU_CHN ch, FILE *src, FILE *dst, uint32_t streams) {
    feeder p = {.q=obs_create(), .src=src, .streams=streams};
    if (!p.q) return 1;
    obs_enable(p.q, 1);
    pthread_t thread;
    uint64_t cpu = nanos(CLOCK_PROCESS_CPUTIME_ID);
    fprintf(dst, "T %" PRIu64 "\n", epoch);
    int rc = pthread_create(&thread, NULL, produce, &p);
    if (!rc) {
        rc = consume(p.q, ch, dst);
        atomic_store(&p.stop, 1);
        pthread_join(thread, NULL);
        fprintf(dst, "S %" PRIu64 " %" PRIu64 "\n", p.max_send,
                nanos(CLOCK_PROCESS_CPUTIME_ID)-cpu);
    }
    obs_destroy(p.q);
    return rc || p.failed || !app_alive() || fflush(dst);
}
static int number(const char *s, uint64_t *out) {
    if (!*s || strspn(s, "0123456789") != strlen(s)) return 1;
    errno = 0;
    *out = strtoull(s, NULL, 10);
    return errno != 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--epoch")) {
        printf("%" PRIu64 "\n", nanos(CLOCK_MONOTONIC) + UINT64_C(2000000000));
        return 0;
    }
    uint64_t pid;
    if (argc != 6 || number(argv[4], &pid) || number(argv[5], &epoch)) return 2;
    if (!pid || !epoch) return 2;
    if (epoch && (epoch < nanos(CLOCK_MONOTONIC) || epoch > nanos(CLOCK_MONOTONIC)+5000000000ULL)) return 2;
    if (pid) {
        char path[64];
        snprintf(path, sizeof path, "/proc/%" PRIu64 "/stat", pid);
        app_stat = open(path, O_RDONLY | O_CLOEXEC);
        if (app_stat < 0 || !app_alive()) return 2;
    }
    FILE *src = fopen(argv[2], "rb");
    uint32_t header[2];
    if (!src || !fread(header, sizeof header, 1, src) || header[0] != 0x354d4350 ||
        !header[1] || header[1] > 128) return 2;
    FILE *dst = fopen(argv[3], "wbx");
    if (!dst) return 2;
    int rc = run(argv[1], src, dst, header[1]);
    if (fclose(src)) rc = 1;
    if (fclose(dst)) rc = 1;
    if (app_stat >= 0) close(app_stat);
    struct rusage usage;
    if (!getrusage(RUSAGE_SELF, &usage))
        fprintf(stderr, "peak_rss_KiB=%ld rc=%d\n", usage.ru_maxrss, rc);
    return rc;
}
