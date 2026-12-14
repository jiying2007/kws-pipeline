#define _POSIX_C_SOURCE 200809L
#include "pcr02_wake.h"
#ifdef PCR02_PENDING_REPLAY
int pcr02_finish_replay(pcr02_wake *w);
#endif
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/resource.h>
#ifdef KWS_B_PROFILE
#include "b_profile.h"
#include <inttypes.h>
#endif

struct replay_state {
    unsigned count;
    unsigned long long delivery;
};

static void report(void *opaque, const pcr02_hit *hit) {
    struct replay_state *state = opaque;
    ++state->count;
    if (state->delivery)
        fprintf(stderr, "R1_DELIVERY %u %llu\n", hit->keyword_id, state->delivery);
    printf("{\"keyword_id\":%u,\"slot\":%u,\"word\":\"%s\",\"confidence\":%.6f,\"end_sample\":%llu}\n",
           hit->keyword_id, hit->slot, hit->word, (double)hit->confidence,
           (unsigned long long)hit->end_sample);
}

static long long ns(clockid_t id) {
    struct timespec now;
    if (clock_gettime(id, &now)) return -1;
    return (long long)now.tv_sec * 1000000000 + now.tv_nsec;
}

/* Upper bounds in ms for full 40 ms blocks. Bin 1001 includes all overflows. */
static unsigned long long bins[1002];
static unsigned percentile(unsigned long long blocks, unsigned pct) {
    unsigned long long target = (blocks * pct + 99) / 100;
    for (unsigned i = 0; i < 1002; ++i) {
        if (bins[i] >= target) return i;
        target -= bins[i];
    }
    return 1001;
}

/* Preserve the external 640-sample observation clock while exercising
 * nonuniform feed boundaries within each block, including the short tail. */
static int split_feed(pcr02_wake *w, const unsigned char *pcm, size_t bytes) {
    static const size_t sizes[] = {2, 318, 638, 322};
    if (bytes > 1280 || bytes % 2) return -1;
    for (size_t i = 0; bytes && i < sizeof sizes / sizeof sizes[0]; ++i) {
        size_t n = bytes < sizes[i] ? bytes : sizes[i];
        if (pcr02_feed(w, pcm, n)) return -1;
        pcm += n;
        bytes -= n;
    }
    return bytes ? -1 : 0;
}

/* Diagnostic clock only. The outer read and timing bins remain 40 ms. */
static int step_feed(pcr02_wake *w, struct replay_state *state,
                     const unsigned char *pcm, size_t bytes, unsigned long long offset) {
    if (bytes % 2) return -1;
    while (bytes) {
        size_t n = bytes > 160 ? 160 : bytes;
        offset += n;
        state->delivery = offset / 2;
        if (pcr02_feed(w, pcm, n)) return -1;
        pcm += n;
        bytes -= n;
    }
    return 0;
}

int main(int argc, char **argv) {
    struct replay_state state = {0};
    const int split = argc == 2 && !strcmp(argv[1], "--split-live");
    const int live_timing = argc == 2 && !strcmp(argv[1], "--live-timing");
    const int step = argc == 2 && !strcmp(argv[1], "--step-live");
    const int live = step || split || live_timing || (argc == 2 && !strcmp(argv[1], "--live-delivery"));
    const int delivery = live || (argc == 2 && !strcmp(argv[1], "--delivery"));
#ifdef KWS_B_PROFILE
    const int trace_blocks = argc == 2 && !strcmp(argv[1], "--blocks");
    b_profile_snapshot previous = {0};
#else
    enum { trace_blocks = 0 };
#endif
    unsigned char buffer[1281] = {0};
    pcr02_wake *w = pcr02_open(report, &state);
    if (!w) return 2;
    int rc = 1;
    if (argc == 2 && !strcmp(argv[1], "--self-test")) {
        if (pcr02_feed(w, buffer, 1) == 0 || pcr02_feed(w, NULL, 2) == 0 ||
            !pcr02_set_floors(w, NAN, 0) || !pcr02_set_floors(w, 0, 1.1f) ||
            pcr02_set_floors(w, 0, 0)) goto done;
        for (int i = 0; i < 100; i++) {
            if (pcr02_feed(w, buffer+1, 1280)) goto done;
            if (i == 48) pcr02_reset(w);
        }
        if (!state.count) rc = 0;
    } else if (argc == 1 || delivery || trace_blocks || (argc == 2 && !strcmp(argv[1], "--timing"))) {
        const int timing = live_timing || (argc == 2 && !delivery);
        long long max_cpu = 0, cpu_at_peak = 0, late_wall = 0, late_cpu = 0;
        unsigned long long cpu_late = 0;
        unsigned long long bytes = 0;
        unsigned long long late = 0;
#ifdef KWS_B_PROFILE
        b_profile_reset();
#endif
        long long peak = 0;
        long long start = ns(CLOCK_PROCESS_CPUTIME_ID);
        for (;;) {
            size_t n = fread(buffer+1, 1, 1280, stdin);
            if (!n) break;
            if (delivery || trace_blocks) state.delivery = (bytes+n)/2;
            long long before = ns(CLOCK_MONOTONIC);
            long long thread_start = timing ? ns(CLOCK_THREAD_CPUTIME_ID) : 0;
            if (step) {
                if (step_feed(w, &state, buffer+1, n, bytes)) goto done;
            } else if (split ? split_feed(w, buffer+1, n) : pcr02_feed(w, buffer+1, n)) goto done;
            long long used = timing ? ns(CLOCK_THREAD_CPUTIME_ID) - thread_start : 0;
            long long took = ns(CLOCK_MONOTONIC) - before;
            if (before < 0 || took < 0 || thread_start < 0 || used < 0) goto done;
#ifdef KWS_B_PROFILE
            if (trace_blocks) {
                b_profile_snapshot snap;
                if (b_profile_get(&snap, sizeof snap) || snap.timer_errors || snap.saturated) goto done;
                fprintf(stderr, "R1_BLOCK %llu %zu %lld %lld %u", bytes/1280, n, took, used, state.count);
                for (unsigned i = B_PROFILE_FRONTEND; i <= B_PROFILE_HEAD; ++i)
                    fprintf(stderr, " %" PRIu64 " %" PRIu64,
                            snap.stage[i].calls - previous.stage[i].calls,
                            snap.stage[i].total_ns - previous.stage[i].total_ns);
                fputc('\n', stderr);
                previous = snap;
            }
#endif
            if (n == 1280) {
                ++bins[took > 1000000000 ? 1001 : (took + 999999) / 1000000];
                if (took > 40000000) {
                    ++late;
                    late_wall += took;
                    late_cpu += used;
                }
                if (used > 40000000) ++cpu_late;
                if (used > max_cpu) max_cpu = used;
            }
            if (took > peak) cpu_at_peak = used;
            if (took > peak) peak = took;
            bytes += n;
        }
#ifdef PCR02_PENDING_REPLAY
        if (ferror(stdin) || (!live && pcr02_finish_replay(w))) goto done;
#endif
        struct rusage usage;
        long long cpu = ns(CLOCK_PROCESS_CPUTIME_ID) - start;
        if (ferror(stdin) || !bytes || start < 0 || cpu < 0 || getrusage(RUSAGE_SELF, &usage)) goto done;
        const unsigned long long blocks = bytes / 1280;
        if (timing)
            fprintf(stderr, "R1_TIMING max_full_cpu_ns=%lld cpu_at_peak_ns=%lld"
                    " full_cpu_late=%llu late_wall_ns=%lld late_cpu_ns=%lld\n",
                    max_cpu, cpu_at_peak, cpu_late, late_wall, late_cpu);
#ifdef KWS_B_PROFILE
        b_profile_snapshot snapshot;
        if (b_profile_get(&snapshot, sizeof(snapshot)) || snapshot.timer_errors ||
            snapshot.saturated) goto done;
        for (unsigned i = B_PROFILE_FRONTEND; i <= B_PROFILE_HEAD; ++i) {
            const b_profile_stage *s = &snapshot.stage[i];
            if (s->failed_calls || s->timed_calls != s->calls) goto done;
            fprintf(stderr, "R1_STAGE %u calls=%" PRIu64 " wall_ns=%" PRIu64 "\n",
                    i, s->calls, s->total_ns);
        }
#endif
        if (live) fprintf(stderr, "R1_FEED_ONLY %s %llu\n",
                          step ? "step" : split ? "split" : "block", bytes/2);
        if (delivery || trace_blocks) fprintf(stderr, "R1_DELIVERY_COMPLETE %llu\n", bytes/2);
        fprintf(stderr, "bytes=%llu events=%u cpu_ns=%lld max_feed_ns=%lld peak_rss_kib=%ld model=%s pack=%s"
                " full_blocks=%llu late=%llu p95_bin_ms=%u p99_bin_ms=%u\n",
                bytes, state.count, cpu, peak, usage.ru_maxrss, pcr02_model_sha256(), pcr02_pack_sha256(),
                blocks, late, percentile(blocks, 95), percentile(blocks, 99));
        rc = 0;
    } else {
        fprintf(stderr, "usage: pcr02_replay [--self-test|--timing|--delivery|--live-delivery|--live-timing|--split-live|--step-live"
#ifdef KWS_B_PROFILE
                "|--blocks"
#endif
                "] (stdin: mono 16 kHz PCM16LE)\n");
    }
done:
    pcr02_close(w);
    return rc;
}
