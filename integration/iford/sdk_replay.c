#define _POSIX_C_SOURCE 200809L
#include "iford_kws.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <time.h>
#include <sys/resource.h>

static uint64_t nanos(clockid_t id) {
    struct timespec ts;
    if (clock_gettime(id, &ts)) return 0;
    return (uint64_t)ts.tv_sec*1000000000 + ts.tv_nsec;
}

static void hit(void *ctx, unsigned stream, unsigned word, unsigned end, unsigned gen) {
    (void)gen;
    fprintf(ctx, "E %u %u %u\n", stream, word, end);
}

typedef struct {
    iford_kws *q;
    FILE *src;
    unsigned streams;
    uint64_t epoch, max_send;
    unsigned stride, prefix;
} feeder;

static int feed(feeder *p) {
    uint64_t total = 0, seq = 0;
    for (unsigned i = 0; i < p->streams; i++) {
        uint32_t len;
        if (!fread(&len, sizeof len, 1, p->src) || !len || len > 960000 ||
            total + len > 2880000) return 1;
        for (unsigned pos = 0; pos < len;) {
            /* Aligned modes include 80 extra samples in the first packet.
             * The business reader instead supplies fixed 40 ms frames. */
            int16_t x[720];
            unsigned n = p->stride + (pos ? 0 : p->prefix);
            if (n > len-pos) n = len-pos;
            if (fread(x, sizeof *x, n, p->src) != n) return 1;
            uint64_t due = p->epoch + (total+n)*62500;
            struct timespec ts = {due/1000000000, due%1000000000};
            int rc;
            do rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
            while (rc == EINTR);
            if (rc) return 1;
            uint64_t start = nanos(CLOCK_MONOTONIC);
            iford_frame s = {seq++, total/16, due, i, pos+n, pos+n == len};
            int sent = start < due || start-due > 160000000 ? -3 :
                       iford_kws_push(p->q, s, x, 2*n);
            if (sent != 1) {
                fprintf(stderr, "push=%d stream=%u end=%u late_ns=%" PRIu64 "\n",
                        sent, i, pos+n, start < due ? 0 : start-due);
                return 1;
            }
            uint64_t elapsed = nanos(CLOCK_MONOTONIC) - start;
            if (elapsed > p->max_send) p->max_send = elapsed;
            total += n;
            pos += n;
        }
    }
    return fgetc(p->src) != EOF || ferror(p->src);
}

int main(int argc, char **argv) {
    int fixed = argc == 6 && !strcmp(argv[5], "--business40");
    if (argc != 5 && (argc != 6 || (!fixed && strcmp(argv[5], "--paired")))) return 2;
    char *tail;
    errno = 0;
    unsigned long pid = strtoul(argv[4], &tail, 10);
    if (errno || *tail || !pid || pid > INT32_MAX) return 2;
    FILE *src = fopen(argv[2], "rb");
    uint32_t header[2];
    if (!src || !fread(header, sizeof header, 1, src) || header[0] != 0x354d4350 ||
        !header[1] || header[1] > 128) return 2;
    FILE *dst = fopen(argv[3], "wbx");
    if (!dst) return 2;
    iford_kws *q = iford_kws_open(argv[1], pid, hit, dst, dst);
    if (!q) return 1;
    iford_frame probe = {0};
    int16_t zero = 0;
    int rc = iford_kws_push(q, probe, &zero, sizeof zero) != 0;
    iford_kws_enable(q, 1);
    feeder p = {q, src, header[1], nanos(CLOCK_MONOTONIC)+200000000, 0,
                argc == 6 ? 640u : 320u, fixed ? 0u : 80u};
    fprintf(dst, "T %" PRIu64 "\n", p.epoch);
    uint64_t cpu = nanos(CLOCK_PROCESS_CPUTIME_ID);
    rc = rc || feed(&p);
    rc |= iford_kws_close(q, !rc);
    fprintf(dst, "S %" PRIu64 " %" PRIu64 "\n", p.max_send,
            nanos(CLOCK_PROCESS_CPUTIME_ID)-cpu);
    if (ferror(dst) || fclose(src)) rc = 1;
    if (fclose(dst)) rc = 1;
    struct rusage usage;
    if (!getrusage(RUSAGE_SELF, &usage))
        fprintf(stderr, "peak_rss_KiB=%ld rc=%d\n", usage.ru_maxrss, rc);
    return rc;
}
