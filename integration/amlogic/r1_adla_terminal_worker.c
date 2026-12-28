#define _POSIX_C_SOURCE 200809L
#include "r1_adla_terminal_worker.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "r1_terminal_pcm.h"

enum work_state { EMPTY, PENDING, RUNNING, READY };
/* AArch64 libc configurations can require at least 128 KiB. */
enum { WORKER_STACK_BYTES = 256 * 1024 };

struct r1_adla_terminal_worker {
    pthread_mutex_t mutex;
    pthread_cond_t wake;
    pthread_t thread;
    enum work_state state;
    int stopping, veto;
    fsmn_event key;
    size_t samples, acoustic_end;
    r1_adla_terminal_timing timing;
    int16_t pcm[R1_TERMINAL_PCM_MAX];
    r1_terminal_pcm scorer;
};

uint64_t r1_adla_terminal_now_ns(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        return 0;
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

static int same_event(const fsmn_event *a, const fsmn_event *b)
{
    return a->segment == b->segment && a->keyword_id == b->keyword_id &&
           a->model_frame == b->model_frame && a->first_token_frame == b->first_token_frame &&
           a->dependency_end_sample == b->dependency_end_sample;
}

static void *run(void *arg)
{
    r1_adla_terminal_worker *w = arg;
    pthread_mutex_lock(&w->mutex);
    while (!w->stopping) {
        if (w->state != PENDING) {
            pthread_cond_wait(&w->wake, &w->mutex);
            continue;
        }
        w->state = RUNNING;
        w->timing.started_ns = r1_adla_terminal_now_ns();
        pthread_mutex_unlock(&w->mutex);
        float score;
        int veto = r1_terminal_pcm_score(&w->scorer, w->pcm, w->samples, w->acoustic_end, &score) &&
                   score < R1_TERMINAL_PCM_V59_CUTOFF;
        pthread_mutex_lock(&w->mutex);
        w->timing.finished_ns = r1_adla_terminal_now_ns();
        w->veto = veto;
        w->state = READY;
    }
    pthread_mutex_unlock(&w->mutex);
    return NULL;
}

r1_adla_terminal_worker *r1_adla_terminal_worker_create(void)
{
    r1_adla_terminal_worker *w = calloc(1, sizeof(*w));
    if (!w)
        return NULL;
    if (pthread_mutex_init(&w->mutex, NULL)) {
        free(w);
        return NULL;
    }
    if (pthread_cond_init(&w->wake, NULL)) {
        pthread_mutex_destroy(&w->mutex);
        free(w);
        return NULL;
    }
    pthread_attr_t attr;
    int error = pthread_attr_init(&attr);
    if (!error) {
        error = pthread_attr_setstacksize(&attr, WORKER_STACK_BYTES);
        if (!error) {
            r1_terminal_pcm_init(&w->scorer);
            error = pthread_create(&w->thread, &attr, run, w);
        }
        pthread_attr_destroy(&attr);
    }
    if (error) {
        pthread_cond_destroy(&w->wake);
        pthread_mutex_destroy(&w->mutex);
        free(w);
        return NULL;
    }
    return w;
}

void r1_adla_terminal_worker_destroy(r1_adla_terminal_worker *w)
{
    if (!w)
        return;
    pthread_mutex_lock(&w->mutex);
    w->stopping = 1;
    pthread_cond_signal(&w->wake);
    pthread_mutex_unlock(&w->mutex);
    pthread_join(w->thread, NULL);
    pthread_cond_destroy(&w->wake);
    pthread_mutex_destroy(&w->mutex);
    free(w);
}

size_t r1_adla_terminal_worker_bytes(void)
{
    return sizeof(r1_adla_terminal_worker);
}

int r1_adla_terminal_worker_offer(r1_adla_terminal_worker *w, const fsmn_event *key,
                                  const int16_t *pcm, size_t samples, size_t acoustic_end)
{
    return r1_adla_terminal_worker_offer_spans(w, key, pcm, samples, NULL, 0, acoustic_end);
}

int r1_adla_terminal_worker_offer_spans(r1_adla_terminal_worker *w, const fsmn_event *key,
    const int16_t *head, size_t head_samples, const int16_t *tail, size_t tail_samples,
    size_t acoustic_end)
{
    if (!w || !key || !head || !head_samples || head_samples > R1_TERMINAL_PCM_MAX ||
        tail_samples > R1_TERMINAL_PCM_MAX - head_samples || (tail_samples && !tail) ||
        acoustic_end > head_samples + tail_samples ||
        key->abi != FSMN_SDK_ABI || key->keyword_id != 1 || pthread_mutex_trylock(&w->mutex))
        return 0;
    int accepted = w->state == EMPTY || w->state == READY;
    if (accepted) {
        memcpy(w->pcm, head, head_samples * sizeof(*head));
        if (tail_samples)
            memcpy(w->pcm + head_samples, tail, tail_samples * sizeof(*tail));
        w->key = *key;
        w->samples = head_samples + tail_samples;
        w->acoustic_end = acoustic_end;
        w->timing = (r1_adla_terminal_timing){.segment = key->segment, .frame = key->model_frame,
            .submitted_ns = r1_adla_terminal_now_ns()};
        w->state = PENDING;
        pthread_cond_signal(&w->wake);
    }
    pthread_mutex_unlock(&w->mutex);
    return accepted;
}

void r1_adla_terminal_worker_timing(r1_adla_terminal_worker *w, r1_adla_terminal_timing *timing)
{
    if (!w || !timing)
        return;
    pthread_mutex_lock(&w->mutex);
    *timing = w->timing;
    pthread_mutex_unlock(&w->mutex);
}

enum r1_adla_terminal_decision r1_adla_terminal_worker_take(r1_adla_terminal_worker *w,
    const fsmn_event *key)
{
    if (!w || !key || pthread_mutex_trylock(&w->mutex))
        return R1_TERMINAL_UNAVAILABLE;
    enum r1_adla_terminal_decision decision = R1_TERMINAL_UNAVAILABLE;
    if (w->state == READY && same_event(&w->key, key)) {
        decision = w->veto ? R1_TERMINAL_VETO : R1_TERMINAL_KEEP;
        w->state = EMPTY;
    }
    pthread_mutex_unlock(&w->mutex);
    return decision;
}
