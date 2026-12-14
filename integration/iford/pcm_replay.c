/* Research only. R1 and IFORD run in independent processes on the same sample clock. */
#define _POSIX_C_SOURCE 200809L
#include "replay_clock.h"
#include <stdlib.h>
#include <inttypes.h>

static uint64_t epoch;
static FILE *trace;
static unsigned stream;
#ifdef R5_R1
#include "pcr02_wake.h"
static pcr02_wake *wake;
static void on_hit(void *opaque, const pcr02_hit *hit) {
    (void)opaque;
    if (!trace) return; /* Discard any warm-up callback before stream zero. */
    fprintf(trace, "E %u %u %" PRIu64 "\n", stream, hit->keyword_id, hit->end_sample);
}
#else
#include "pcm_ctc.h"
static r5_pcm pcm;
#ifndef R5_FEATURES
#include "ipu_client.h"
#endif
#endif

static int wait_for(uint64_t target) {
    if (!epoch) return 0;
    struct timespec ts = {(time_t)(target/1000000000), (long)(target%1000000000)};
    int rc;
    do rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
    while (rc == EINTR);
#ifdef R5_R1
    if (rc || !app_alive()) return 1;
    uint64_t now = nanos(CLOCK_MONOTONIC);
    if (now > target + 160000000) {
        fprintf(stderr, "stream=%u late_ns=%" PRIu64 "\n", stream, now-target);
        return 1;
    }
    return 0;
#else
    return rc || !app_alive() || nanos(CLOCK_MONOTONIC) > target + 160000000;
#endif
}

#if defined(R5_R1) || defined(R5_FEATURES)
static int replay(unsigned ch, FILE *src, FILE *dst, uint32_t streams) {
    (void)ch;
#else
static int replay(MI_IPU_CHN ch, FILE *src, FILE *dst, uint32_t streams) {
#endif
    uint64_t total = 0;
    trace = dst;
#ifndef R5_FEATURES
    fprintf(dst, "T %" PRIu64 "\n", epoch);
#endif
    for (stream = 0; stream < streams; stream++) {
        uint32_t len;
        if (!fread(&len, sizeof len, 1, src) || !len || len > 16000*60 ||
            total + len > 16000*180) return 1;
#ifdef R5_R1
        pcr02_reset(wake);
#else
        r5_reset(&pcm);
#ifndef R5_FEATURES
        memset(state, 0, sizeof state);
#endif
#endif
        for (uint32_t offset = 0; offset < len;) {
            int16_t x[720];
            unsigned n = offset ? 640 : 720;
            if (n > len - offset) n = len - offset;
            if (fread(x, sizeof *x, n, src) != n) return 1;
            /* Charge the first window when its last sample is available.
             * Keep the IPU invocation on the original pair boundary. */
#if defined(R5_EARLY) && !defined(R5_R1)
            unsigned first = offset ? 320 : 400;
            if (n <= first) first = 0;
            if (first && wait_for(epoch + (total+first)*62500)) return 1;
#ifndef R5_FEATURES
            uint64_t early = nanos(CLOCK_MONOTONIC), early_cpu = nanos(CLOCK_PROCESS_CPUTIME_ID);
#endif
            for (unsigned i=0; i<first; ++i) if (r5_push(&pcm, x[i]) < 0) return 1;
#ifndef R5_FEATURES
            early = nanos(CLOCK_MONOTONIC)-early;
            early_cpu = nanos(CLOCK_PROCESS_CPUTIME_ID)-early_cpu;
#endif
#elif !defined(R5_R1)
            unsigned first = 0;
#endif
            total += n;
            offset += n;
            uint64_t target = epoch + total*62500;
            if (wait_for(target)) return 1;
#ifndef R5_FEATURES
            uint64_t start = nanos(CLOCK_MONOTONIC), cpu = nanos(CLOCK_PROCESS_CPUTIME_ID), ipu = 0;
#endif
#ifdef R5_R1
            if (pcr02_feed(wake, x, n*sizeof *x)) return 1;
#else
            for (unsigned i = first; i < n; i++) if (r5_push(&pcm, x[i]) < 0) return 1;
            if (pcm.pending == 2 || (offset == len && pcm.pending)) {
                if (pcm.pending == 1) memset(pcm.block + 32, 0, 32*sizeof(float));
#ifdef R5_FEATURES
                if (!fwrite(pcm.block, sizeof pcm.block, 1, dst)) return 1;
#else
                float scores[LOGITS];
                if (invoke(ch, pcm.block, scores, &ipu)) return 1;
                for (unsigned i = 0; i < pcm.pending; i++) {
                    unsigned end = 400 + pcm.decoder.frame*320;
                    unsigned id = r5_accept(&pcm.decoder, scores + 5*i);
                    if (id) fprintf(dst, "E %u %u %u\n", stream, id, end);
                }
#endif
                pcm.pending = 0;
            }
#endif
#ifndef R5_FEATURES
            uint64_t now = nanos(CLOCK_MONOTONIC), used = nanos(CLOCK_PROCESS_CPUTIME_ID)-cpu;
#if defined(R5_EARLY) && !defined(R5_R1)
            fprintf(dst, "A %u %u %" PRIu64 " %" PRIu64 "\n", stream, offset, early, early_cpu);
#endif
            fprintf(dst, "B %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                    stream, offset, ipu, now-start, epoch ? now-target : now-start, used);
#if !defined(R5_R1)
            if (ipu) {
                /* Capture valid frames only. Diagnostic output is outside processing time. */
                fprintf(dst, "D %u %u\n", stream, pcm.decoder.frame);
            }
#endif
#endif
            if (ferror(dst)) return 1;
        }
    }
    return !app_alive() || fgetc(src) != EOF || ferror(src) || fflush(dst);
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
#if !defined(R5_FEATURES) && !defined(R5_R1)
    if (!pid || !epoch) return 2;
#endif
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
#ifdef R5_R1
    wake = pcr02_open(on_hit, NULL);
    if (!wake) return 1;
    fprintf(stderr, "model=%s frontend=%s\n", pcr02_model_sha256(), pcr02_pack_sha256());
    if (epoch) {
        /* Prime the same kernel before the paired clock starts, then reset at stream 0. */
        const int16_t silence[720] = {0};
        uint64_t t = nanos(CLOCK_MONOTONIC);
        if (pcr02_feed(wake, silence, sizeof silence)) {
            pcr02_close(wake);
            return 1;
        }
        fprintf(stderr, "warm_ns=%" PRIu64 "\n", nanos(CLOCK_MONOTONIC)-t);
    }
    int rc = replay(0, src, dst, header[1]);
    pcr02_close(wake);
#elif defined(R5_FEATURES)
    int rc = replay(0, src, dst, header[1]);
#else
    int rc = run(argv[1], src, dst, header[1]);
#endif
    if (fclose(src)) rc = 1;
    if (fclose(dst)) rc = 1;
    if (app_stat >= 0) close(app_stat);
    struct rusage usage;
    if (!getrusage(RUSAGE_SELF, &usage))
        fprintf(stderr, "peak_rss_KiB=%ld rc=%d\n", usage.ru_maxrss, rc);
    return rc;
}
