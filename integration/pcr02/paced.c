/* SPDX-License-Identifier: Apache-2.0
 * Independent PCM clock and worker. No SHM, capture device or vendor session. */
#define _POSIX_C_SOURCE 200809L
#include "pcr02_wake.h"
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>

#ifdef PCR02_REPEAT_PACED
void repeat_paced_reset(void);
int repeat_paced_feed(pcr02_wake *, const void *, size_t);
int repeat_paced_finish(FILE *);
#endif

#ifdef PCR02_STALL_CAP
enum { CAP = PCR02_STALL_CAP, BLOCK = 1280 };
static unsigned long long stall_seq, stall_count;
#else
enum { CAP = 16, BLOCK = 1280 };
#endif
#define PERIOD 40000000LL
#define SAMPLE_NS 62500LL
typedef unsigned long long count_t;
typedef long long tick;
#ifdef PCR02_SLOW_QUEUE
int slow_queue_open(int frame_balance);
unsigned slow_queue_work(void);
static const char *schedule;
static count_t work_histogram[7];
void slow_queue_close(void);
int slow_queue_reset(void);
void slow_queue_primary(uint64_t end_sample);
int slow_queue_feed(pcr02_wake *, const void *, size_t, uint64_t *);
typedef struct {
    count_t seq, base, stop;
    tick delay;
} slow_proposal;
static slow_proposal proposals[32];
static unsigned buffered, proposed, stale_proposals, cancelled;
static count_t segment_base;
#endif
#ifdef PCR02_XIAO_BURSTS
/* Independent repeated-stall probe. Record in the worker, emit after join. */
static const count_t stops[] = {45, 133, 264, 341, 428, 559};
enum { BURSTS = sizeof stops / sizeof stops[0] };
typedef struct {
    tick due, start, delay, caught;
    count_t current, hit_seq, caught_seq;
    unsigned depth;
} burst;
static burst bursts[BURSTS], *active;
static unsigned started;
#endif
#ifdef PCR02_RECOVERY
/* One isolated stall. Times are relative to the last required enqueue's due time. */
static struct {
    tick due, start, cpu, hit, hit_cpu, caught, caught_cpu;
    count_t current, hit_seq, sample, caught_seq;
} recovery;
#endif
typedef struct {
    count_t seq;
    tick due, queued;
    unsigned char data[BLOCK];
} frame;

static struct {
    pthread_mutex_t mu;
    pthread_cond_t ready;
    frame ring[CAP];
    unsigned first, size, high;
    count_t produced, dropped, producer_late;
    tick jitter;
    int done, failed;
} q = { .mu = PTHREAD_MUTEX_INITIALIZER, .ready = PTHREAD_COND_INITIALIZER };

/* Single invocation. The worker is joined before the summary is written. */
static FILE *events, *stats;
#ifdef PCR02_SLOW_QUEUE
/* Only the worker writes during playback. Keep the short-run format, and
 * drain complete batches outside the queue mutex for long recordings. */
static int drain_proposals(void) {
    for (unsigned i = 0; i < buffered; ++i) {
        const slow_proposal *p = &proposals[i];
        if (fprintf(stats, "candidate seq=%llu base=%llu stop=%llu delay_ns=%lld\n",
                    p->seq, p->base, p->stop, p->delay) < 0) return -1;
    }
    buffered = 0;
    return 0;
}
#endif

typedef struct {
    pcr02_wake *engine;
    count_t consumed, resets, events, late, slow, generation_drops;
    tick segment, max_wait, max_finish, max_feed, max_event, max_cpu;
    int error, metrics;
    tick feed_cpu;
    count_t cpu_over, feed_over, queue_over, jitter_over;
} worker;

#ifdef PCR02_LATE_TRACE
/* Bounded diagnostic buffer. Never print from inside the timing interval. */
typedef struct {
    count_t seq;
    tick jitter, wait, wall, cpu;
    long voluntary, involuntary, minor, major;
} late_frame;

enum { MAX_LATE = 256 };
static late_frame late_rows[MAX_LATE];
static count_t switched, yielded, faulted;

static int capture_late(const frame *f, const worker *w, tick begin, tick end, tick cpu,
                        const struct rusage *start) {
    struct rusage stop;
    if (getrusage(RUSAGE_THREAD, &stop)) return -1;
    long v = stop.ru_nvcsw - start->ru_nvcsw, i = stop.ru_nivcsw - start->ru_nivcsw;
    long m = stop.ru_minflt - start->ru_minflt, j = stop.ru_majflt - start->ru_majflt;
    if (v < 0 || i < 0 || m < 0 || j < 0) return -1;
    if (i) ++switched;
    if (v) ++yielded;
    if (m || j) ++faulted;
    if (end - f->due > PERIOD && w->late < MAX_LATE) {
        late_rows[w->late] = (late_frame){f->seq, f->queued - f->due, begin - f->queued,
                                          end - begin, cpu, v, i, m, j};
    }
    return 0;
}

static int emit_late(const worker *w) {
    if (w->late > MAX_LATE) return -1;
    fprintf(stats, "switches %llu %llu %llu\n", switched, yielded, faulted);
    for (count_t n = 0; n < w->late; ++n) {
        const late_frame *f = &late_rows[n];
        fprintf(stats, "late %llu %lld %lld %lld %lld %ld %ld %ld %ld\n",
                f->seq, f->jitter, f->wait, f->wall, f->cpu, f->voluntary,
                f->involuntary, f->minor, f->major);
    }
    return 0;
}
#endif

#ifdef PCR02_REPEAT_COST
unsigned repeat_extractions(void);
typedef struct {
    count_t blocks, windows, late, slow;
    tick cpu, max_cpu, max_finish;
} cost_group;

static cost_group groups[3];
static unsigned previous_windows;

static void record_cost(unsigned windows, tick cpu, tick wall, tick finish) {
    cost_group *g = &groups[windows ? 0 : previous_windows ? 1 : 2];
    previous_windows = windows;
    g->blocks++;
    g->windows += windows;
    g->late += finish > PERIOD;
    g->slow += wall > PERIOD;
    g->cpu += cpu;
    if (cpu > g->max_cpu) g->max_cpu = cpu;
    if (finish > g->max_finish) g->max_finish = finish;
}

static void report_cost(FILE *out) {
    const char *names[] = {"active", "following", "other"};
    for (unsigned i = 0; i < 3; ++i) {
        const cost_group *g = &groups[i];
        fprintf(out, "cost group=%s blocks=%llu windows=%llu late=%llu slow=%llu"
                " cpu_ns=%lld max_cpu_ns=%lld max_finish_ns=%lld\n",
                names[i], g->blocks, g->windows, g->late, g->slow,
                g->cpu, g->max_cpu, g->max_finish);
    }
}
#endif

/* Exclusive budget crossings, not a diagnosis of scheduler behaviour. */
static void account(worker *w, tick cpu, tick feed, tick wait, tick finish) {
    w->feed_cpu += cpu;
    if (finish <= PERIOD) return;
    if (cpu > PERIOD) ++w->cpu_over;
    else if (feed > PERIOD) ++w->feed_over;
    else if (wait + feed > PERIOD) ++w->queue_over;
    else ++w->jitter_over;
}

static tick now(clockid_t id) {
    struct timespec t;
    if (clock_gettime(id, &t)) return -1;
    return (tick)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static int sleep_to(tick t) {
    struct timespec until = {(time_t)(t / 1000000000LL), (long)(t % 1000000000LL)};
    int rc;
    do rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, NULL);
    while (rc == EINTR);
    return rc;
}

static void high(tick *peak, tick value) {
    if (*peak < value) *peak = value;
}

/* Caller holds q.mu. Full queue invalidates the entire pending generation. */
static void enqueue(const frame *f) {
    if (q.size == CAP) {
        q.dropped += CAP;
        q.size = 0;
    }
    q.ring[(q.first + q.size++) % CAP] = *f;
    ++q.produced;
    if (q.high < q.size) q.high = q.size;
}

static frame dequeue(void) {
    frame f = q.ring[q.first];
    q.first = (q.first + 1) % CAP;
    --q.size;
    return f;
}

static void report(void *opaque, const pcr02_hit *hit) {
    worker *w = opaque;
    tick stamp = now(CLOCK_MONOTONIC);
    pthread_mutex_lock(&q.mu);
    int stale = q.dropped != w->generation_drops;
    pthread_mutex_unlock(&q.mu);
    if (stale) return;
#ifdef PCR02_SLOW_QUEUE
    slow_queue_primary(hit->end_sample);
#endif
    tick delay = stamp - w->segment - (tick)hit->end_sample * SAMPLE_NS;
    if (stamp < 0 || delay < 0) { w->error = 1; return; }
    high(&w->max_event, delay);
#ifdef PCR02_XIAO_BURSTS
    if (active && !active->hit_seq) {
        active->hit_seq = active->current;
        active->delay = delay;
    }
#endif
#ifdef PCR02_RECOVERY
    if (recovery.start && !recovery.hit) {
        recovery.hit = stamp;
        recovery.hit_cpu = now(CLOCK_THREAD_CPUTIME_ID);
        recovery.sample = (count_t)hit->end_sample;
        recovery.hit_seq = recovery.current;
    }
#endif
    ++w->events;
    fprintf(events, "{\"keyword_id\":%u,\"slot\":%u,\"word\":\"%s\",\"confidence\":%.6f,\"end_sample\":%llu}\n",
           hit->keyword_id, hit->slot, hit->word, (double)hit->confidence,
           (count_t)hit->end_sample);
}

static void *consume(void *opaque) {
    worker *w = opaque;
    count_t next = 0;
    for (;;) {
        pthread_mutex_lock(&q.mu);
        while (!q.size && !q.done) pthread_cond_wait(&q.ready, &q.mu);
        if (!q.size) { pthread_mutex_unlock(&q.mu); break; }
        frame f = dequeue();
        w->generation_drops = q.dropped;
#ifdef PCR02_XIAO_BURSTS
        if (started < BURSTS && f.seq == stops[started]) {
            active = &bursts[started++];
            active->due = f.due + (tick)stall_count * PERIOD;
            while (q.produced < f.seq + 1 + stall_count && !q.done)
                pthread_cond_wait(&q.ready, &q.mu);
            active->depth = q.size;
        }
#elif defined(PCR02_STALL_CAP)
        /* Only the independent fault injector waits. Keep the producer running
         * and retain the original generation for stale callback rejection. */
        if (stall_count && f.seq == stall_seq) {
            while (q.produced < stall_seq + 1 + stall_count && !q.done)
                pthread_cond_wait(&q.ready, &q.mu);
        }
#endif
        pthread_mutex_unlock(&q.mu);
        tick begin = now(CLOCK_MONOTONIC);
#ifdef PCR02_XIAO_BURSTS
        if (active) {
            active->current = f.seq;
            if (!active->start) active->start = begin;
        }
#endif
#ifdef PCR02_RECOVERY
        recovery.current = f.seq;
        if (stall_count && f.seq == stall_seq) {
            recovery.due = f.due + (tick)stall_count * PERIOD;
            recovery.start = begin;
            recovery.cpu = now(CLOCK_THREAD_CPUTIME_ID);
        }
#endif
        if (!w->consumed || f.seq != next) {
            if (f.seq != next) ++w->resets;
            pcr02_reset(w->engine);
#ifdef PCR02_SLOW_QUEUE
            if (slow_queue_reset()) ++cancelled;
            segment_base = f.seq;
#endif
#ifdef PCR02_REPEAT_PACED
            repeat_paced_reset();
#endif
#ifdef PCR02_REPEAT_COST
            previous_windows = 0;
#endif
            w->segment = f.due - PERIOD;
        }
        next = f.seq + 1;
#ifdef PCR02_LATE_TRACE
        struct rusage usage;
        if (getrusage(RUSAGE_THREAD, &usage)) w->error = 1;
#endif
#ifdef PCR02_REPEAT_COST
        unsigned before = repeat_extractions();
#endif
        tick cpu = now(CLOCK_THREAD_CPUTIME_ID);
#ifdef PCR02_SLOW_QUEUE
        uint64_t proposal = 0;
        int rc = slow_queue_feed(w->engine, f.data, BLOCK, &proposal);
        if (!rc && schedule) {
            unsigned work = slow_queue_work();
            if (work >= sizeof(work_histogram)/sizeof(work_histogram[0])) rc = -1;
            else ++work_histogram[work];
        }
        if (!rc && proposal) {
            pthread_mutex_lock(&q.mu);
            tick stamp = now(CLOCK_MONOTONIC);
            if (q.dropped != w->generation_drops) ++stale_proposals;
            else if (stamp < f.due ||
                     (proposal-1)/640 != f.seq-segment_base) rc = -1;
            else {
                proposals[buffered++] = (slow_proposal){
                    f.seq, segment_base, proposal, stamp-f.due
                };
                ++proposed;
            }
            pthread_mutex_unlock(&q.mu);
            if (buffered == sizeof(proposals)/sizeof(proposals[0]) && drain_proposals()) rc = -1;
        }
#elif defined(PCR02_REPEAT_PACED)
        int rc = repeat_paced_feed(w->engine, f.data, BLOCK);
#else
        int rc = pcr02_feed(w->engine, f.data, BLOCK);
#endif
        tick used = now(CLOCK_THREAD_CPUTIME_ID) - cpu;
        tick end = now(CLOCK_MONOTONIC);
#ifdef PCR02_RECOVERY
        if (recovery.start && !recovery.caught && end <= f.due + PERIOD) {
            recovery.caught = end;
            recovery.caught_cpu = now(CLOCK_THREAD_CPUTIME_ID);
            recovery.caught_seq = f.seq;
        }
#endif
#ifdef PCR02_LATE_TRACE
        if (!w->error && capture_late(&f, w, begin, end, used, &usage)) w->error = 1;
#endif
        if (rc || w->error || begin < f.queued || end < begin || cpu < 0 || used < 0) {
            pthread_mutex_lock(&q.mu);
            q.failed = 1;
            pthread_mutex_unlock(&q.mu);
            break;
        }
        ++w->consumed;
#ifdef PCR02_XIAO_BURSTS
        if (active && !active->caught && end <= f.due + PERIOD) {
            active->caught_seq = f.seq;
            active->caught = end;
        }
#endif
        high(&w->max_cpu, used);
        high(&w->max_wait, begin - f.queued);
        high(&w->max_feed, end - begin);
        high(&w->max_finish, end - f.due);
        if (end - begin > PERIOD) ++w->slow;
        if (end - f.due > PERIOD) ++w->late;
        if (w->metrics) account(w, used, end-begin, begin-f.queued, end-f.due);
#ifdef PCR02_REPEAT_COST
        record_cost(repeat_extractions() - before, used, end-begin, end-f.due);
#endif
    }
    return NULL;
}

static int queue_test(void) {
    worker stats = {0};
    account(&stats, PERIOD, PERIOD, 0, PERIOD);
    account(&stats, PERIOD+1, PERIOD+2, 0, PERIOD+2);
    account(&stats, PERIOD, PERIOD+1, 1, PERIOD+2);
    account(&stats, 1, PERIOD, 1, PERIOD+1);
    account(&stats, 1, PERIOD-1, 1, PERIOD+1);
    if (stats.feed_cpu != 3*PERIOD+3 || stats.cpu_over != 1 || stats.feed_over != 1 ||
        stats.queue_over != 1 || stats.jitter_over != 1) return 1;
    frame f = {0};
    for (unsigned i = 0; i < CAP; ++i) { f.seq = i; enqueue(&f); }
    if (q.dropped || q.high != CAP || dequeue().seq != 0) return 1;
    f.seq = CAP;
    enqueue(&f);
    if (q.size != CAP || q.dropped) return 1;
    ++f.seq;
    enqueue(&f);
    if (q.dropped != CAP || q.size != 1 || q.ring[q.first].seq != CAP + 1) return 1;
    /* The old in-flight generation may not publish events after overflow.
     * Feed the retained silence frame to the real engine and require reset. */
    worker w = {.consumed = 1};
    pcr02_hit old = {.word = "stale"};
    report(&w, &old);
    if (w.error || w.events) return 1;
    w.engine = pcr02_open(report, &w);
    if (!w.engine) return 1;
    q.done = 1;
    consume(&w);
    pcr02_close(w.engine);
    return q.failed || q.size || q.produced != CAP + 2 || w.resets != 1 ||
           w.consumed != 2 || w.generation_drops != CAP || w.events;
}

static int play(FILE *audio, int metrics) {
    worker w = {.metrics = metrics};
    w.engine = pcr02_open(report, &w);
    if (!w.engine) return 2;
    pthread_t thread;
    if (pthread_create(&thread, NULL, consume, &w)) {
        pcr02_close(w.engine);
        return 2;
    }
    int bad = 0;
    tick cpu = now(CLOCK_PROCESS_CPUTIME_ID), start = -1;
    for (;;) {
        frame f = {0};
        size_t n = fread(f.data, 1, BLOCK, audio);
        if (!n) break;
        if (n != BLOCK) { bad = 1; break; }
        if (start < 0) start = now(CLOCK_MONOTONIC);
        f.seq = q.produced;
        f.due = start + ((tick)f.seq + 1) * PERIOD;
        if (start < 0 || sleep_to(f.due)) { bad = 1; break; }
        pthread_mutex_lock(&q.mu);
        f.queued = now(CLOCK_MONOTONIC);
        if (q.failed || f.queued < f.due) {
            pthread_mutex_unlock(&q.mu);
            bad = 1;
            break;
        }
        high(&q.jitter, f.queued - f.due);
        if (f.queued - f.due > PERIOD) ++q.producer_late;
        enqueue(&f);
        pthread_cond_signal(&q.ready);
        pthread_mutex_unlock(&q.mu);
    }
    pthread_mutex_lock(&q.mu);
    q.done = 1;
    pthread_cond_signal(&q.ready);
    pthread_mutex_unlock(&q.mu);
    if (pthread_join(thread, NULL)) return 2;
    tick elapsed = now(CLOCK_MONOTONIC) - start;
    tick used = now(CLOCK_PROCESS_CPUTIME_ID) - cpu;
    pcr02_close(w.engine);
    struct rusage usage;
    if (bad || ferror(audio) || fflush(events) || ferror(events) || q.failed || !q.produced || cpu < 0 ||
        used < 0 || elapsed < 0 || q.produced != w.consumed + q.dropped ||
        getrusage(RUSAGE_SELF, &usage)) return 2;
    fprintf(stats, "paced frames=%llu consumed=%llu dropped=%llu resets=%llu high=%u events=%llu"
            " producer_late=%llu slow=%llu completion_late=%llu max_jitter_ns=%lld"
            " max_wait_ns=%lld max_feed_ns=%lld max_thread_ns=%lld max_finish_ns=%lld"
            " max_event_ns=%lld elapsed_ns=%lld cpu_ns=%lld peak_rss_kib=%ld\n",
            q.produced, w.consumed, q.dropped, w.resets, q.high, w.events, q.producer_late,
            w.slow, w.late, q.jitter, w.max_wait, w.max_feed, w.max_cpu, w.max_finish,
            w.max_event, elapsed, used, usage.ru_maxrss);
    if (w.metrics)
        fprintf(stats, "paced_metrics model=%s pack=%s feed_cpu_ns=%lld cpu_over=%llu"
                " feed_over=%llu queue_over=%llu jitter_over=%llu\n",
                pcr02_model_sha256(), pcr02_pack_sha256(), w.feed_cpu, w.cpu_over,
                w.feed_over, w.queue_over, w.jitter_over);
#ifdef PCR02_SLOW_QUEUE
    if (drain_proposals()) return 2;
    fprintf(stats, "retry proposed=%u stale=%u cancelled=%u\n", proposed, stale_proposals, cancelled);
    if (schedule) {
        fprintf(stats, "schedule %s", schedule);
        for (unsigned i = 0; i < sizeof(work_histogram)/sizeof(work_histogram[0]); ++i)
            fprintf(stats, " %llu", work_histogram[i]);
        fputc('\n', stats);
    }
#elif defined(PCR02_REPEAT_PACED)
    if (repeat_paced_finish(stats)) return 4;
#endif
#ifdef PCR02_REPEAT_COST
    report_cost(stats);
#endif
#ifdef PCR02_LATE_TRACE
    if (emit_late(&w)) return 4;
#endif
#ifdef PCR02_STALL_CAP
#ifdef PCR02_RECOVERY
    if (q.dropped) return 3;
    if (recovery.start < recovery.due || recovery.cpu < 0 ||
        !recovery.hit || !recovery.caught || recovery.hit_cpu < recovery.cpu ||
        recovery.caught_cpu < recovery.cpu) return 4;
    fprintf(stats, "recovery resume_ns=%lld sample=%llu hit_seq=%llu hit_ns=%lld hit_cpu_ns=%lld"
            " caught_seq=%llu caught_ns=%lld caught_cpu_ns=%lld\n",
            recovery.start - recovery.due, recovery.sample, recovery.hit_seq,
            recovery.hit - recovery.start, recovery.hit_cpu - recovery.cpu,
            recovery.caught_seq, recovery.caught - recovery.start, recovery.caught_cpu - recovery.cpu);
#endif
#ifdef PCR02_XIAO_BURSTS
    for (unsigned i = 0; i < started; ++i) {
        const burst *b = &bursts[i];
        fprintf(stats, "burst seq=%llu depth=%u resume_ns=%lld hit_seq=%llu delay_ns=%lld"
                " caught_seq=%llu catch_ns=%lld\n", stops[i], b->depth, b->start - b->due,
                b->hit_seq, b->delay, b->caught_seq, b->caught ? b->caught - b->start : -1LL);
    }
    if (started != BURSTS || q.produced != 590) return 4;
#endif
    fprintf(stats, "stall cap=%u seq=%llu count=%llu ring_bytes=%zu\n",
            (unsigned)CAP, stall_seq, stall_count, sizeof(q.ring));
    if (q.produced < stall_seq + 1 + stall_count) return 4;
#endif
    return q.dropped ? 3 : 0;
}

#ifdef PCR02_STALL_CAP
static int bounded_decimal(const char *s, count_t *out) {
    if (!*s) return 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9') return 0;
        *out = *out * 10 + (unsigned)(*s - '0');
        if (*out > 1000000) return 0;
    }
    return 1;
}
#endif

#ifdef PCR02_SLOW_QUEUE
static int run_queue(int argc, char **argv) {
#else
int main(int argc, char **argv) {
#endif
    events = stdout;
    stats = stderr;
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return queue_test();
#ifdef PCR02_STALL_CAP
    if (argc != 7 || strcmp(argv[1], "--stall") ||
        !bounded_decimal(argv[2], &stall_seq) || !bounded_decimal(argv[3], &stall_count) ||
        stall_count > 64) return 2;
#ifdef PCR02_XIAO_BURSTS
    if (stall_seq != stops[0] || (stall_count != 0 && stall_count != 10 && stall_count != 18)) return 2;
#endif
    argc -= 3;
    argv += 3;
#endif
    if (argc == 4 && !strcmp(argv[1], "--record")) {
        FILE *audio = fopen(argv[2], "rb");
        if (!audio) return 2;
        int fd = open(argv[3], O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0 || !(events = fdopen(fd, "w"))) {
            if (fd >= 0) close(fd);
            fclose(audio);
            return 2;
        }
        stats = events;
        int rc = play(audio, 1);
        if (fclose(audio) || ferror(events)) rc = 2;
        if (fprintf(events, "result=%d\n", rc) < 0) rc = 2;
        if (fclose(events)) rc = 2;
        return rc;
    }
    if (argc != 1 && (argc != 2 || strcmp(argv[1], "--metrics"))) return 2;
    return play(stdin, argc == 2);
}
#ifdef PCR02_SLOW_QUEUE
int main(int argc, char **argv) {
    if (argc >= 3 && !strcmp(argv[1], "--schedule")) {
        schedule = argv[2];
        if (strcmp(schedule, "frames") && strcmp(schedule, "chunks")) return 2;
        argc -= 2;
        argv += 2;
    }
    if (slow_queue_open(schedule && !strcmp(schedule, "frames"))) return 2;
    int rc = run_queue(argc, argv);
    slow_queue_close();
    return rc;
}
#endif
