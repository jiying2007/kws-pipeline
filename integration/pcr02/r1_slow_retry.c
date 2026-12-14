/* Noncommercial diagnostic. Only the isolated adapter test
 * routes retry events through the native callback. */
#define _POSIX_C_SOURCE 200809L
#ifdef PCR02_SLOW_ADAPTER
/* Bypass the test linker's wrappers for both underlying SDK instances. */
#define pcr02_open __real_pcr02_open
#define pcr02_reset __real_pcr02_reset
#define pcr02_feed __real_pcr02_feed
#define pcr02_close __real_pcr02_close
#define pcr02_set_floors __real_pcr02_set_floors
#endif
#include "pcr02_wake.h"
#include <errno.h>
#include <sys/resource.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { SPAN = 53760, BLOCK = 640, CAP = SPAN + BLOCK };
typedef struct {
    int16_t ring[CAP];
    uint64_t samples, frames, previous, first, wo, due, last_hit, candidate_first;
    unsigned last, peak, triggers, skipped, attempts, accepted, hits;
    unsigned replaying, count, word;
    uint64_t end;
    pcr02_wake *second;
    int next, budget, warm, active;
    int frame_balance, long_gap;
    uint64_t before;
    double cost, worst;
} RetryState;
#ifdef PCR02_SLOW_ADAPTER
static _Thread_local RetryState *current;
#define s (*current)
#else
static RetryState s;
#endif
#if defined(PCR02_SLOW_QUEUE) && !defined(PCR02_SLOW_ADAPTER)
/* Single-worker probe only. Count actual primary and retry classifier calls. */
static unsigned queue_work;
unsigned slow_queue_work(void) { return queue_work; }
#endif

#ifndef PCR02_SLOW_QUEUE
static int trace_peaks, trace_wo;
static int weak_wo;
static int paired_slow;
static double weak_deficit;

/* Only the offline retry scheduler can consume this provisional WO.
 * Keep the original nonblank sequence intact for the primary decoder. */
static void observe_wo(const double *scores, unsigned best) {
    double deficit = scores[0] - scores[4];
    double lead = scores[4] - fmax(fmax(scores[1], scores[2]), fmax(scores[3], scores[5]));
    if (trace_wo)
        fprintf(stderr, "WO %" PRIu64 " %u %.9g %.9g\n", s.frames, best, deficit, lead);
    if (!weak_wo || best || s.peak != 3 || deficit <= 0 || deficit > lead) return;
    uint64_t gap = s.frames - s.previous;
    if (gap < 9 || gap > (paired_slow ? 20u : 18u) || (s.wo && deficit >= weak_deficit)) return;
    if (gap > 18 && s.wo && s.wo - s.first <= 18) return;
    s.first = s.previous;
    s.wo = s.frames;
    weak_deficit = deficit;
}
#ifdef PCR02_RETRY_GAP_STUDY
static int retry_gap23;
unsigned retry_k2_gap_limit(void) {
    return s.replaying && retry_gap23 ? 23u : 22u;
}
#endif
static unsigned retry_last, retry_frame;
#endif

static int peak(unsigned label) {
    uint64_t n = s.frames++;
    unsigned inner_limit = s.long_gap ? 18u : 16u;
    unsigned middle_min = 23, middle_max = s.long_gap ? 40u : 36u;
#ifndef PCR02_SLOW_QUEUE
    if (paired_slow) {
        inner_limit = 20;
        if (s.wo && s.wo - s.first > 18) {
            middle_min = 41;
            middle_max = 45;
        }
    }
#endif
    if (s.wo && n - s.wo > middle_max) s.wo = 0;
    if (label && label != s.last) {
#ifndef PCR02_SLOW_QUEUE
        if (trace_peaks) fprintf(stderr, "MAIN %" PRIu64 " %u\n", n, label);
#endif
        int ready = s.wo && label == 3 && n - s.wo >= middle_min;
        /* At most one retry in flight. Only the slower experimental band
         * can overlap the next triple. Keep the earlier deadline. */
        if (ready && s.due && inner_limit != 20) return -1;
        if (ready && !s.due) {
            /* Freeze this triple before a later peak can replace s.first. */
            s.candidate_first = 720 + 480 * s.first;
            s.due = 720 + 480 * (n + s.wo - s.first + 14);
            ++s.triggers;
        }
        s.wo = 0;
        if (label == 4 && s.peak == 3 && n - s.previous >= 9 &&
            n - s.previous <= inner_limit) {
            s.first = s.previous;
            s.wo = n;
        }
        s.peak = label;
        s.previous = n;
    }
    s.last = label;
    return 0;
}

int repeat_observe(const double *scores) {
#if defined(PCR02_SLOW_QUEUE) && !defined(PCR02_SLOW_ADAPTER)
    ++queue_work;
#endif
#ifdef PCR02_SLOW_ADAPTER
    if (!current) return -1;
#endif
#ifdef PCR02_SLOW_QUEUE
    if (s.replaying) return 0;
#else
    if (s.replaying && !trace_peaks) return 0;
#endif
    if (!s.replaying && 720 + 480 * s.frames > s.samples) return -1;
    unsigned best = 0;
    for (unsigned i = 0; i < 6; ++i) {
        if (!isfinite(scores[i])) return -1;
        if (scores[i] > scores[best]) best = i;
    }
#ifndef PCR02_SLOW_QUEUE
    if (s.replaying) {
        if (best && best != retry_last) fprintf(stderr, "FAST %u %u\n", retry_frame, best);
        ++retry_frame;
        retry_last = best;
        return 0;
    }
    if (trace_wo || weak_wo) observe_wo(scores, best);
#endif
    return peak(best);
}

static void hit(void *unused, const pcr02_hit *e) {
    (void)unused;
    if (s.replaying) {
        ++s.count;
        s.word = e->keyword_id;
        s.end = e->end_sample;
    } else {
        ++s.hits;
        /* Suppression uses dependency endpoints, never delivery block ends. */
        s.last_hit = e->end_sample;
        printf("HIT %u %" PRIu64 "\n", (unsigned)e->keyword_id, s.samples);
    }
}

static int16_t filtered(uint64_t stop, int i) {
    static const int weights[5] = {1, 4, 6, 4, 1};
    int sum = 0;
    for (int j = -2; j <= 2; ++j) {
        int back = SPAN - (i + j);
        /* Do not replay samples already owned by the previous wake. */
        if (back > 0 && back <= SPAN && (uint64_t)back <= stop &&
            stop-back >= s.last_hit)
            sum += weights[j+2] * s.ring[(stop-back) % CAP];
    }
    return (int16_t)(sum >= 0 ? sum / 16 : -((-sum+15) / 16));
}

static void finish_attempt(void) {
    if (!s.warm && s.second) {
        pcr02_close(s.second);
        s.second = NULL;
    }
    s.active = 0;
    s.due = 0;
}

static int chunk_budget(int remaining, uint64_t distance, int block) {
    int slots = 1 + (int)((distance + block - 1) / block);
    int steps = (remaining + slots - 1) / slots;
    /* Keep at least one chunk until its final right tap is available. */
    int reserve = distance ? (int)(distance / (2*BLOCK)) + 1 : 0;
    if (remaining <= reserve) return 0;
    return steps < remaining-reserve ? steps : remaining-reserve;
}

static uint64_t frames_at(uint64_t samples) {
    return samples < 720 ? 0 : 1 + (samples-720)/480;
}

/* Share a ceiling on network frames across the primary and accelerated streams.
 * A partial last input may only reduce the available right-hand filter taps. */
static int frame_limit(int next, uint64_t before, uint64_t now, uint64_t stop, int block) {
    if (now >= stop) return SPAN/2;
    uint64_t distance = stop-now;
    int slots = 1 + (int)((distance+block-1)/block);
    int primary = (int)(frames_at(now)-frames_at(before));
    int total = (int)(frames_at(now+(slots-1)*block)-frames_at(before));
    int done = (int)frames_at(next);
    int left = (int)frames_at(SPAN/2)-done;
    int grant = (total+left+slots-1)/slots-primary;
    if (grant <= 0) return next;
    if (grant > left) grant = left;
    int endpoint = 240 + (done+grant)*480;
    int available = (SPAN-(int)distance-1)/2;
    return endpoint < available ? endpoint : available;
}

static int retry(void) {
    uint64_t stop = s.due;
    int ready = s.samples >= stop;
    if (ready && s.samples - stop >= BLOCK) return -1;
    if (!ready && !s.budget) return 0;
    if (s.last_hit >= s.candidate_first) {
        finish_attempt();
        ++s.skipped;
        return 0;
    }
    clock_t start = clock();
    s.replaying = 1;
    if (!s.active) {
#ifndef PCR02_SLOW_QUEUE
        retry_last = retry_frame = 0;
#endif
        s.count = s.word = 0;
        s.end = s.next = 0;
        s.cost = s.worst = 0;
        if (s.second) pcr02_reset(s.second);
        else s.second = pcr02_open(hit, NULL);
        if (!s.second) return -1;
        s.active = 1;
    }
    int16_t pcm[BLOCK];
    int rc = 0;
    int limit = SPAN/2;
    if (s.frame_balance) {
        limit = frame_limit(s.next, s.before, s.samples, stop, -s.budget);
    } else if (s.budget < 0) {
        limit = s.next + BLOCK * chunk_budget((SPAN/2 - s.next)/BLOCK,
                                              ready ? 0 : stop-s.samples, -s.budget);
    } else if (s.budget > 0 && s.next + s.budget*BLOCK < limit) {
        limit = s.next + s.budget*BLOCK;
    }
    while (s.next < limit && !rc) {
        int count = limit-s.next < BLOCK ? limit-s.next : BLOCK;
        /* The final right-hand tap is zero outside the fixed window. */
        if (!ready && stop + 2*(s.next+count) + 1 > s.samples + SPAN) break;
        for (int j = 0; j < count; ++j) pcm[j] = filtered(stop, 2*(s.next+j));
        rc = pcr02_feed(s.second, pcm, count*sizeof(*pcm));
        s.next += count;
    }
    if (ready) finish_attempt();
    s.replaying = 0;
    clock_t finish = clock();
    if (rc || finish < start || start == (clock_t)-1 || finish == (clock_t)-1) return -1;
    double ms = (finish-start)*1000.0/CLOCKS_PER_SEC;
    s.cost += ms;
    if (ms > s.worst) s.worst = ms;
    if (!ready) return 0;
    if (s.next != SPAN/2) return -1;
    ++s.attempts;
    int accepted = s.count == 1 && s.word == 2 && s.end >= SPAN/2 - 6400 && s.end <= SPAN/2;
    if (accepted) {
        ++s.accepted;
        s.last_hit = stop;
    }
#ifndef PCR02_SLOW_QUEUE
    printf("RETRY %" PRIu64 " %" PRIu64 " %u %u %" PRIu64 " %d %.3f %.3f\n",
           stop, s.samples, s.count, s.word, s.end, accepted,
           s.cost, s.worst);
#endif
    return 0;
}

#ifdef PCR02_SLOW_QUEUE
/* Single worker. Candidate publication is owned by the queue generation guard. */
#ifndef PCR02_SLOW_ADAPTER
int slow_queue_open(int frame_balance) {
    s.frame_balance = frame_balance;
    s.second = pcr02_open(hit, NULL);
    return s.second ? 0 : -1;
}

void slow_queue_close(void) {
    if (s.second) pcr02_close(s.second);
    s.second = NULL;
}

#endif
static int reset_retry(RetryState *state) {
    int pending = !!state->due;
    pcr02_wake *second = state->second;
    memset(state, 0, sizeof(*state));
    state->second = second;
    state->warm = 1;
    state->budget = -BLOCK;
#ifdef PCR02_SLOW_ADAPTER_FRAMES
    state->frame_balance = 1;
#endif
    pcr02_reset(second);
    return pending;
}
#ifndef PCR02_SLOW_ADAPTER
int slow_queue_reset(void) {
    int mode = s.frame_balance;
    int pending = reset_retry(&s);
    s.frame_balance = mode;
    return pending;
}
#endif

void slow_queue_primary(uint64_t end_sample) {
    s.last_hit = end_sample;
}

int slow_queue_feed(pcr02_wake *engine, const void *data, size_t bytes, uint64_t *proposal) {
#ifndef PCR02_SLOW_ADAPTER
    queue_work = 0;
#endif
    if (!data || !bytes || bytes > BLOCK*2 || bytes%2 || !s.second) return -1;
    const unsigned char *input = data;
    s.before = s.samples;
    for (size_t i = 0; i < bytes/2; ++i) {
        memcpy(&s.ring[s.samples % CAP], input+2*i, 2);
        ++s.samples;
    }
    if (pcr02_feed(engine, data, bytes)) return -1;
    unsigned before = s.accepted;
    uint64_t due = s.due;
    if (due && retry()) return -1;
    *proposal = s.accepted != before ? due : 0;
    return s.frames == frames_at(s.samples) ? 0 : -1;
}
#ifdef PCR02_SLOW_ADAPTER
/* The synchronous classifier hook lacks a user pointer. Bind only for the
 * duration of feed. History follows the handle across worker changes. */
typedef struct {
    RetryState retry;
    pcr02_wake *engine;
    pcr02_sink sink;
    void *user;
} Session;

static void primary_hit(void *context, const pcr02_hit *event) {
    Session *session = context;
    slow_queue_primary(event->end_sample);
    session->sink(session->user, event);
}

pcr02_wake *__wrap_pcr02_open(pcr02_sink sink, void *context) {
    if (!sink) return NULL;
    Session *session = calloc(1, sizeof(*session));
    if (!session) return NULL;
    session->sink = sink;
    session->user = context;
    session->engine = pcr02_open(primary_hit, session);
    if (session->engine) {
        session->retry.second = pcr02_open(hit, NULL);
        if (session->retry.second) {
            reset_retry(&session->retry);
            return (pcr02_wake *)session;
        }
        pcr02_close(session->engine);
    }
    free(session);
    return NULL;
}

void __wrap_pcr02_reset(pcr02_wake *w) {
    Session *session = (Session *)w;
    if (!session) return;
    pcr02_reset(session->engine);
    reset_retry(&session->retry);
}

int __wrap_pcr02_set_floors(pcr02_wake *w, float nihao, float repeat) {
    Session *session = (Session *)w;
    if (!session) return -1;
    int rc = pcr02_set_floors(session->engine, nihao, repeat);
    if (rc) reset_retry(&session->retry);
    return rc;
}

void __wrap_pcr02_close(pcr02_wake *w) {
    Session *session = (Session *)w;
    if (!session) return;
    pcr02_close(session->retry.second);
    pcr02_close(session->engine);
    free(session);
}

int __wrap_pcr02_feed(pcr02_wake *w, const void *data, size_t bytes) {
    Session *session = (Session *)w;
    if (!session) return -1;
    if (!data || !bytes || bytes%2) {
        __wrap_pcr02_reset(w);
        return -1;
    }
    RetryState *previous = current;
    current = &session->retry;
    const unsigned char *pcm = data;
    while (bytes) {
        size_t count = bytes > BLOCK*2 ? BLOCK*2 : bytes;
        uint64_t proposal = 0;
        if (slow_queue_feed(session->engine, pcm, count, &proposal)) {
            current = previous;
            __wrap_pcr02_reset(w);
            return -1;
        }
        if (proposal) {
            const pcr02_hit event = {2, 0, "小窝小窝", -1.f, proposal};
            session->sink(session->user, &event);
        }
        pcm += count;
        bytes -= count;
    }
    current = previous;
    return 0;
}
#endif
#else
static int self_test(void) {
    const double faint[] = {3, 0, 0, 0, 2, 1};
    const double rival[] = {3, 0, 0, 0, 2, 1.5};
    weak_wo = 1;
    s.long_gap = 1;
    s.frames = 1;
    if (peak(3)) return 20;
    s.frames = 18;
    observe_wo(rival, 0);
    if (s.wo) return 21;
    observe_wo(faint, 0);
    if (s.wo != 18 || peak(0)) return 22;
    s.frames = 56;
    if (peak(3) || s.due != 720+480*(56+17+14)) return 23;
    memset(&s, 0, sizeof(s));
    weak_wo = 0;
    for (int mode = 0; mode < 2; ++mode) {
        int block = mode ? 317 : BLOCK;
        for (int gap = 9; gap <= 20; ++gap) {
            for (int phase = 0; phase < block; ++phase) {
                uint64_t now = 720 + 480*100 + phase;
                uint64_t stop = 720 + 480*(100+gap+14);
                int next = 0;
                while (1) {
                    int limit = frame_limit(next, now-block, now, stop, block);
                    if (limit < next || limit > SPAN/2) return 10;
                    if (now < stop && (uint64_t)(2*limit+1) > now+SPAN-stop) return 11;
                    uint64_t work = frames_at(now)-frames_at(now-block)
                                  + frames_at(limit)-frames_at(next);
                    if (work > (block == BLOCK ? 5u : 3u)) return 12;
                    next = limit;
                    if (now >= stop) break;
                    now += block;
                }
                if (next != SPAN/2) return 13;
                int remaining = SPAN/(2*BLOCK);
                int distance = (gap+14)*480-phase;
                for (;;) {
                    int steps = chunk_budget(remaining, distance > 0 ? distance : 0, block);
                    if (steps > (block == BLOCK ? 3 : 2)) return 7;
                    remaining -= steps;
                    if (distance <= 0) break;
                    if (remaining*2*BLOCK < distance+1) return 8;
                    distance -= block;
                }
                if (remaining) return 9;
            }
        }
    }
    for (int extend = 0; extend <= 2; ++extend) {
        paired_slow = extend == 2;
        for (unsigned inner = 16; inner <= 21; ++inner) {
            for (unsigned middle = 36; middle <= 46; ++middle) {
                memset(&s, 0, sizeof(s));
                s.long_gap = extend;
                unsigned last = 1 + inner + middle;
                for (unsigned i = 0; i <= last; ++i)
                    if (peak(i == 1 || i == last ? 3 : i == 1+inner ? 4 : 0)) return 18;
                int expected = inner <= (extend ? 18u : 16u) && middle <= (extend ? 40u : 36u);
                if (paired_slow && inner >= 19 && inner <= 20 && middle >= 41 && middle <= 45)
                    expected = 1;
                if (s.due != (expected ? 720+480*(last+inner+14) : 0)) return 19;
            }
        }
    }
    memset(&s, 0, sizeof(s));
    s.long_gap = 1;
    for (unsigned i = 0; i <= 94; ++i)
        if (peak(i == 1 || i == 62 || i == 94 ? 3 : i == 21 || i == 71 ? 4 : 0)) return 24;
    if (s.triggers != 1 || s.due != 720 + 480*96) return 25;
    paired_slow = 0;
    memset(&s, 0, sizeof(s));
    for (unsigned i = 0; i <= 50; ++i)
        if (peak(i == 1 || i == 50 ? 3 : i == 15 ? 4 : 0)) return 1;
    if (s.due != 720+480*78 || s.triggers != 1 || s.candidate_first != 1200) return 2;
    /* A second pair while the first retry is pending cannot move its start. */
    for (unsigned i = 51; i <= 60; ++i)
        if (peak(i == 60 ? 4 : 0)) return 14;
    if (s.first != 50 || s.candidate_first != 1200) return 15;
    s.last_hit = s.candidate_first;
    s.samples = s.due;
    if (retry() || s.due || s.skipped != 1) return 16;
    s.due = 720+480*78;
    s.samples = s.last_hit = s.due;
    if (retry() || s.due || s.skipped != 2) return 3;
    memset(&s, 0, sizeof(s));
    for (unsigned i = 0; i <= 52; ++i)
        if (peak(i == 1 || i == 52 ? 3 : i == 15 ? 4 : 0)) return 4;
    if (s.due) return 5;
    s.ring[0] = -17;
    if (filtered(2, SPAN-2) != -7 || filtered(2, SPAN-4) != -2) return 6;
    uint64_t stop = CAP + SPAN + 1;
    s.ring[1] = 160;
    if (filtered(stop, 0) != 60 || filtered(stop, 2) != 10) return 17;
    s.last_hit = stop - SPAN + 1;
    return filtered(stop, 0) != 0 || filtered(stop, 2) != 0;
}

static int64_t ns(clockid_t id) {
    struct timespec t;
    if (clock_gettime(id, &t)) return -1;
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return self_test();
    size_t block = BLOCK;
    const char *path = NULL;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--odd")) block = 317;
        else if (!strcmp(argv[i], "--trace-peaks")) trace_peaks = 1;
        else if (!strcmp(argv[i], "--trace-wo")) trace_wo = 1;
        else if (!strcmp(argv[i], "--long-gap")) s.long_gap = 1;
#ifdef PCR02_RETRY_GAP_STUDY
        else if (!strcmp(argv[i], "--retry-gap23")) retry_gap23 = 1;
        else if (!strcmp(argv[i], "--weak-wo")) weak_wo = 1;
        else if (!strcmp(argv[i], "--paired-slow")) paired_slow = 1;
#endif
        else if (!strcmp(argv[i], "--spread") && !s.budget) s.budget = 3;
        else if (!strcmp(argv[i], "--balanced") && !s.budget) s.budget = -1;
        else if (!strcmp(argv[i], "--frame-balance") && !s.budget) {
            s.budget = -1;
            s.frame_balance = 1;
        }
        else if (!strcmp(argv[i], "--warm")) s.warm = 1;
        else if (!strcmp(argv[i], "--paced") && !path && i+1 < argc) path = argv[++i];
        else return 2;
    }
    if (s.budget < 0) s.budget = -(int)block;
    else if (s.budget && block == 317) s.budget = 2;
#ifdef PCR02_RETRY_GAP_STUDY
    if (retry_gap23 && (!s.long_gap || path)) return 2;
    if (weak_wo && !retry_gap23) return 2;
    if (paired_slow && !weak_wo) return 2;
#endif
    if (path && (trace_peaks || trace_wo || block != BLOCK || !freopen(path, "rb", stdin))) return 2;
    pcr02_wake *w = pcr02_open(hit, NULL);
    if (!w) return 3;
    if (s.warm) {
        s.second = pcr02_open(hit, NULL);
        if (!s.second) {
            pcr02_close(w);
            return 3;
        }
    }
    int16_t pcm[BLOCK];
    size_t bytes;
    int rc = 0;
    int64_t epoch = ns(CLOCK_MONOTONIC), total = 0, worst = 0, lag = 0, wall = 0;
    unsigned late = 0, heavy = 0, blocks = 0;
    unsigned retry_blocks = 0, retry_late = 0;
    int64_t retry_max = 0, other_max = 0;
    unsigned slow_block = 0, slow_work = 0, missed_start = 0;
    int64_t slow_start = 0, slow_cpu = 0, slow_wall = 0;
    while ((bytes = fread(pcm, 1, block*2, stdin))) {
        int64_t begin = 0, cpu = 0, due = 0;
        if (path) {
            if (epoch < 0 || bytes != sizeof(pcm)) { rc = 6; break; }
            due = epoch + (int64_t)blocks * 40000000;
            struct timespec deadline = {due/1000000000, due%1000000000};
            int err;
            do { err = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, NULL); }
            while (err == EINTR);
            begin = ns(CLOCK_MONOTONIC);
            cpu = ns(CLOCK_PROCESS_CPUTIME_ID);
            if (err || begin < due || cpu < 0) { rc = 6; break; }
        }
        s.before = s.samples;
        for (size_t i = 0; i < bytes/2; ++i) s.ring[s.samples++ % CAP] = pcm[i];
        if (bytes % 2 || pcr02_feed(w, pcm, bytes)) {
            rc = 4;
            break;
        }
        int scheduled = s.due && (s.budget || s.samples >= s.due);
        if (s.due && retry()) {
            rc = 4;
            break;
        }
        if (path) {
            int64_t used = ns(CLOCK_PROCESS_CPUTIME_ID)-cpu;
            int64_t end = ns(CLOCK_MONOTONIC);
            if (used < 0 || end < begin) { rc = 6; break; }
            total += used;
            if (used > worst) worst = used;
            if (end-begin > wall) wall = end-begin;
            if (end-due > lag) {
                lag = end-due;
                slow_block = blocks;
                slow_start = begin-due;
                slow_cpu = used;
                slow_wall = end-begin;
                slow_work = scheduled;
            }
            missed_start += begin-due > 40000000;
            late += end-due > 40000000;
            heavy += used > 40000000;
            if (scheduled) {
                ++retry_blocks;
                retry_late += end-due > 40000000;
                if (used > retry_max) retry_max = used;
            } else if (used > other_max) other_max = used;
            ++blocks;
        }
    }
    if (ferror(stdin) || s.samples < 720 || (s.samples-720)/480+1 != s.frames ||
        s.triggers != s.attempts + s.skipped + !!s.due) rc = 5;
    if (path) printf("SLOW %u %u %u %" PRId64 " %" PRId64 " %" PRId64 "\n",
                     slow_block, slow_work, missed_start, slow_start, slow_cpu, slow_wall);
    if (path) printf("WORK %u %u %" PRId64 " %" PRId64 "\n",
                     retry_blocks, retry_late, retry_max, other_max);
    printf("END %" PRIu64 " %" PRIu64 " %u %u %u %u %u %u %zu\n",
           s.samples, s.frames, s.hits, s.triggers, s.skipped, s.attempts, s.accepted,
           (unsigned)!!s.due, sizeof(s));
    if (s.second) pcr02_close(s.second);
    if (path) {
        struct rusage u;
        if (getrusage(RUSAGE_SELF, &u) || s.samples != (uint64_t)blocks*BLOCK) rc = 6;
        else printf("PACE %u %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 " %u %u %ld\n",
                    blocks, total, worst, wall, lag, heavy, late, (long)u.ru_maxrss);
    }
    pcr02_close(w);
    return rc;
}
#endif
