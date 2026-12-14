#define _POSIX_C_SOURCE 200809L
#include "iford_kws.h"
#include "observer.h"
#include "pcm_ctc.h"
#include "ipu_client.h"
#include <inttypes.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stdlib.h>
#include "observer_consumer.h"

struct iford_kws {
    observer *queue;
    char *model;
    iford_hit hit;
    void *ctx;
    FILE *trace;
    sem_t ready;
    pthread_t worker;
    atomic_int failed;
    int started;
};

/* ipu_client owns process-wide MI state. Publish before pthread_create. */
static atomic_flag busy = ATOMIC_FLAG_INIT;
static iford_kws *active;

static int replay(MI_IPU_CHN ch, FILE *src, FILE *dst, uint32_t blocks) {
    (void)src;
    (void)blocks;
    iford_kws *s = active;
    if (!app_alive()) return 1;
    s->started = 1;
    sem_post(&s->ready);
    int rc = consume_events(s->queue, ch, dst, s->hit, s->ctx);
    if (rc) atomic_store(&s->failed, 1);
    return rc;
}

static void *worker(void *arg) {
    iford_kws *s = arg;
    if (run(s->model, NULL, s->trace, 0)) atomic_store(&s->failed, 1);
    if (!s->started) sem_post(&s->ready);
    return NULL;
}

static void release_session(iford_kws *s) {
    if (app_stat >= 0) close(app_stat);
    app_stat = -1;
    active = NULL;
    if (s) {
        if (s->queue) obs_destroy(s->queue);
        free(s->model);
        free(s);
    }
    atomic_flag_clear(&busy);
}

iford_kws *iford_kws_open(const char *model, uint32_t pid,
                          iford_hit hit, void *ctx, FILE *trace) {
    if (!model || !*model || !hit || !pid || atomic_flag_test_and_set(&busy)) return NULL;
    iford_kws *s = calloc(1, sizeof *s);
    char path[64];
    snprintf(path, sizeof path, "/proc/%" PRIu32 "/stat", pid);
    app_stat = open(path, O_RDONLY | O_CLOEXEC);
    if (!s || app_stat < 0 || !app_alive()) goto fail;
    s->queue = obs_create();
    s->model = strdup(model);
    if (!s->queue || !s->model || sem_init(&s->ready, 0, 0)) goto fail;
    atomic_init(&s->failed, 0);
    s->hit = hit;
    s->ctx = ctx;
    s->trace = trace;
    active = s;
    if (pthread_create(&s->worker, NULL, worker, s)) goto destroy;
    int rc;
    do rc = sem_wait(&s->ready); while (rc && errno == EINTR);
    if (!rc && s->started) return s;
    obs_finish(s->queue);
    pthread_join(s->worker, NULL);
destroy:
    sem_destroy(&s->ready);
fail:
    release_session(s);
    return NULL;
}

void iford_kws_enable(iford_kws *s, int enabled) { obs_enable(s->queue, enabled); }
void iford_kws_reset(iford_kws *s) { obs_cut(s->queue); }
int iford_kws_current(iford_kws *s, unsigned g) {
    return !atomic_load(&s->failed) && obs_current(s->queue, g);
}

int iford_kws_push(iford_kws *s, iford_frame f, const void *pcm, size_t bytes) {
    if (atomic_load(&s->failed)) return -2;
    uint64_t now = nanos(CLOCK_MONOTONIC);
    obs_stamp stamp = {f.sequence, f.capture_ms, f.due_ns ? f.due_ns : now,
                       f.stream, f.end_sample, f.eof, now};
    return obs_send(s->queue, stamp, pcm, bytes);
}

int iford_kws_close(iford_kws *s, int drain) {
    if (!drain) obs_enable(s->queue, 0);
    obs_finish(s->queue);
    if (pthread_join(s->worker, NULL)) return 1;
    int rc = atomic_load(&s->failed) || !app_alive();
    sem_destroy(&s->ready);
    release_session(s);
    return rc;
}
