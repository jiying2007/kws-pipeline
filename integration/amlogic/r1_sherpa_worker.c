#define _POSIX_C_SOURCE 200809L
#include "r1_sherpa_worker.h"

#include <errno.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

enum { kSlots = R1_SHERPA_WORKER_SLOTS, kPacketBytes = 3072, kStackBytes = 512 * 1024 };
enum worker_state { OPEN, DRAIN, STOP };

typedef struct {
    r1_adla_capture_span span;
    size_t size;
#ifdef R1_ADLA_RESEARCH_SHERPA_BOUNDED_GATE
    int restart;
#endif
    unsigned char pcm[kPacketBytes];
} packet;

struct r1_sherpa_worker {
    const SherpaOnnxKeywordSpotter *spotter;
    r1_sherpa_worker_notify notify;
    void *user;
    pthread_t thread;
    sem_t pending;
    atomic_int state, failed;
    atomic_uint input_head, input_tail, output_head, output_tail;
    atomic_uint dropped_input, dropped_results, restarts;
    packet input[kSlots];
    r1_sherpa_pcm_event output[kSlots];
    r1_adla_capture_span last_offer;
    int has_offer, joined;
};

static int save_result(void *opaque, const r1_sherpa_pcm_event *event)
{
    r1_sherpa_worker *worker = opaque;
    if (event->decision != R1_REVIEW_ACCEPT || atomic_load(&worker->state) == STOP)
        return 0;
    unsigned tail = atomic_load_explicit(&worker->output_tail, memory_order_relaxed);
    unsigned head = atomic_load_explicit(&worker->output_head, memory_order_acquire);
    if (tail - head == kSlots) {
        atomic_fetch_add_explicit(&worker->dropped_results, 1, memory_order_relaxed);
        return 0;
    }
    worker->output[tail % kSlots] = *event;
    atomic_store_explicit(&worker->output_tail, tail + 1, memory_order_release);
    if (worker->notify)
        worker->notify(worker->user);
    return 0;
}

static void *run(void *opaque)
{
    r1_sherpa_worker *worker = opaque;
    r1_sherpa_pcm *pcm = NULL;
    uint64_t segment = 0, origin = 0, next = 0;
    unsigned head = 0;
    int error = 0;
    for (;;) {
        int waited;
        do {
            waited = sem_wait(&worker->pending);
        } while (waited && errno == EINTR);
        if (waited) {
            error = 1;
            break;
        }
        int state = atomic_load(&worker->state);
        if (state == STOP)
            break;
        unsigned tail = atomic_load_explicit(&worker->input_tail, memory_order_acquire);
        if (head == tail) {
            if (state == DRAIN) {
                error = pcm && r1_sherpa_pcm_finish(pcm);
                break;
            }
            continue;
        }
        const packet *input = &worker->input[head % kSlots];
        r1_adla_capture_span span = input->span;
        if (!pcm || span.segment != segment || span.first_sample != next
#ifdef R1_ADLA_RESEARCH_SHERPA_BOUNDED_GATE
            || input->restart
#endif
        ) {
            if (pcm) {
                atomic_fetch_add_explicit(&worker->restarts, 1, memory_order_relaxed);
                r1_sherpa_pcm_destroy(pcm);
            }
            pcm = r1_sherpa_pcm_create(worker->spotter, 1, save_result, worker);
            if (!pcm) {
                error = 1;
                break;
            }
            segment = span.segment;
            origin = span.first_sample;
        }
        span.segment_origin = origin;
        next = span.end_sample;
        if (r1_sherpa_pcm_push(pcm, &span, input->pcm, input->size)) {
            error = 1;
            break;
        }
        atomic_store_explicit(&worker->input_head, ++head, memory_order_release);
    }
    if (error)
        atomic_store(&worker->failed, 1);
    r1_sherpa_pcm_destroy(pcm);
    return NULL;
}

r1_sherpa_worker *r1_sherpa_worker_create(const SherpaOnnxKeywordSpotter *spotter,
    r1_sherpa_worker_notify notify, void *user)
{
    if (!spotter)
        return NULL;
    r1_sherpa_worker *worker = calloc(1, sizeof *worker);
    if (!worker)
        return NULL;
    worker->spotter = spotter;
    worker->notify = notify;
    worker->user = user;
    atomic_init(&worker->state, OPEN);
    atomic_init(&worker->failed, 0);
    atomic_init(&worker->input_head, 0);
    atomic_init(&worker->input_tail, 0);
    atomic_init(&worker->output_head, 0);
    atomic_init(&worker->output_tail, 0);
    atomic_init(&worker->dropped_input, 0);
    atomic_init(&worker->dropped_results, 0);
    atomic_init(&worker->restarts, 0);
    if (sem_init(&worker->pending, 0, 0)) {
        free(worker);
        return NULL;
    }
    pthread_attr_t attr;
    int error = pthread_attr_init(&attr);
    if (!error) {
        error = pthread_attr_setstacksize(&attr, kStackBytes);
        if (!error)
            error = pthread_create(&worker->thread, &attr, run, worker);
        pthread_attr_destroy(&attr);
    }
    if (error) {
        sem_destroy(&worker->pending);
        free(worker);
        return NULL;
    }
    return worker;
}

#ifdef R1_ADLA_RESEARCH_SHERPA_BOUNDED_GATE
static int offer(r1_sherpa_worker *worker, const r1_adla_capture_span *span,
    const void *pcm, size_t bytes, int restart)
#else
int r1_sherpa_worker_offer(r1_sherpa_worker *worker, const r1_adla_capture_span *span,
    const void *pcm, size_t bytes)
#endif
{
    if (!worker || !span || !pcm || !bytes || bytes > kPacketBytes || (bytes & 1) ||
        span->segment_origin > span->first_sample || span->first_sample >= span->end_sample ||
        span->end_sample - span->first_sample != bytes / 2 ||
        atomic_load(&worker->state) != OPEN || atomic_load(&worker->failed))
        return -1;
    const r1_adla_capture_span *last = &worker->last_offer;
#ifdef R1_ADLA_RESEARCH_SHERPA_BOUNDED_GATE
    if (worker->has_offer && (span->segment < last->segment || (!restart && span->first_sample < last->end_sample) ||
#else
    if (worker->has_offer && (span->segment < last->segment || span->first_sample < last->end_sample ||
#endif
        (span->segment == last->segment && span->segment_origin != last->segment_origin)))
        return -1;
#ifdef R1_ADLA_RESEARCH_SHERPA_BOUNDED_GATE
    if (restart && (atomic_load(&worker->input_tail) != atomic_load(&worker->input_head) ||
                    atomic_load(&worker->output_tail) != atomic_load(&worker->output_head)))
        return 1;
#endif
    worker->last_offer = *span;
    worker->has_offer = 1;
    unsigned tail = atomic_load_explicit(&worker->input_tail, memory_order_relaxed);
    unsigned head = atomic_load_explicit(&worker->input_head, memory_order_acquire);
    if (tail - head == kSlots) {
        atomic_fetch_add_explicit(&worker->dropped_input, 1, memory_order_relaxed);
        return 1;
    }
    packet *slot = &worker->input[tail % kSlots];
    slot->span = *span;
    slot->size = bytes;
#ifdef R1_ADLA_RESEARCH_SHERPA_BOUNDED_GATE
    slot->restart = restart;
#endif
    memcpy(slot->pcm, pcm, bytes);
    atomic_store_explicit(&worker->input_tail, tail + 1, memory_order_release);
    return sem_post(&worker->pending) ? -1 : 0;
}

#ifdef R1_ADLA_RESEARCH_SHERPA_BOUNDED_GATE
int r1_sherpa_worker_offer(r1_sherpa_worker *worker, const r1_adla_capture_span *span,
    const void *pcm, size_t bytes)
{
    return offer(worker, span, pcm, bytes, 0);
}

int r1_sherpa_worker_try_restart(r1_sherpa_worker *worker, const r1_adla_capture_span *span,
    const void *pcm, size_t bytes)
{
    return offer(worker, span, pcm, bytes, 1);
}
#endif

size_t r1_sherpa_worker_take(r1_sherpa_worker *worker, r1_sherpa_pcm_event events[kSlots])
{
    if (!worker || !events)
        return 0;
    unsigned head = atomic_load_explicit(&worker->output_head, memory_order_relaxed);
    unsigned tail = atomic_load_explicit(&worker->output_tail, memory_order_acquire);
    unsigned count = tail - head;
    for (unsigned i = 0; i < count; ++i)
        events[i] = worker->output[(head + i) % kSlots];
    atomic_store_explicit(&worker->output_head, tail, memory_order_release);
    return count;
}

r1_sherpa_worker_stats r1_sherpa_worker_get_stats(const r1_sherpa_worker *worker)
{
    if (!worker)
        return (r1_sherpa_worker_stats){0};
    return (r1_sherpa_worker_stats){.queued = atomic_load(&worker->input_tail),
        .processed = atomic_load(&worker->input_head), .dropped_input = atomic_load(&worker->dropped_input),
        .dropped_results = atomic_load(&worker->dropped_results), .restarts = atomic_load(&worker->restarts),
        .failed = atomic_load(&worker->failed)};
}

int r1_sherpa_worker_close(r1_sherpa_worker *worker, int drain)
{
    if (!worker)
        return -1;
    if (!worker->joined) {
        atomic_store(&worker->state, drain ? DRAIN : STOP);
        if (sem_post(&worker->pending) || pthread_join(worker->thread, NULL))
            return -1;
        worker->joined = 1;
        if (!drain)
            atomic_store(&worker->output_head, atomic_load(&worker->output_tail));
    }
    return atomic_load(&worker->failed) ? -1 : 0;
}

void r1_sherpa_worker_destroy(r1_sherpa_worker *worker)
{
    if (!worker)
        return;
    r1_sherpa_worker_close(worker, 0);
    if (worker->joined) {
        sem_destroy(&worker->pending);
        free(worker);
    }
}
