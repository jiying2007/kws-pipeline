#include "observer.h"
#include <stdatomic.h>
#include <semaphore.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>

enum { CAPACITY = 4 };
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "nonblocking producer requires lock-free indices");
struct observer {
    obs_frame slots[CAPACITY];
    atomic_uint head, tail, generation;
    sem_t ready;
    int enabled;
    obs_stamp last;
    size_t bytes;
};

observer *obs_create(void) {
    observer *q = calloc(1, sizeof *q);
    if (!q) return NULL;
    if (sem_init(&q->ready, 0, 0)) { free(q); return NULL; }
    atomic_init(&q->head, 0);
    atomic_init(&q->tail, 0);
    atomic_init(&q->generation, 1);
    return q;
}

void obs_cut(observer *q) {
    q->bytes = 0;
    atomic_fetch_add(&q->generation, 1);
}

void obs_enable(observer *q, int enabled) {
    obs_cut(q);
    q->enabled = enabled;
}

int obs_current(observer *q, unsigned generation) {
    return atomic_load(&q->generation) == generation;
}

int obs_send(observer *q, obs_stamp s, const void *data, size_t bytes) {
    if (!q->enabled) return 0;
    unsigned h = atomic_load(&q->head), depth = h - atomic_load(&q->tail);
    if (!data || !bytes || bytes % 2 || bytes > sizeof q->slots[0].samples ||
        depth >= CAPACITY) {
        obs_cut(q);
        return -1;
    }
    uint64_t delta = s.capture_ms - q->last.capture_ms;
    if (q->bytes && (s.stream != q->last.stream || s.sequence != q->last.sequence + 1 ||
        s.capture_ms <= q->last.capture_ms || delta > 144 ||
        delta * 64 < q->bytes || delta * 64 > 3 * q->bytes)) obs_cut(q);
    obs_frame *f = &q->slots[h % CAPACITY];
    f->stamp = s;
    f->generation = atomic_load(&q->generation);
    f->depth = depth + 1;
    f->count = bytes / 2;
    memcpy(f->samples, data, bytes);
    q->bytes = s.eof ? 0 : bytes;
    q->last = s;
    atomic_store(&q->head, h + 1);
    sem_post(&q->ready);
    return 1;
}

void obs_finish(observer *q) { sem_post(&q->ready); }

int obs_receive(observer *q, obs_frame *out) {
    while (sem_wait(&q->ready)) if (errno != EINTR) return -1;
    unsigned t = atomic_load(&q->tail);
    if (t == atomic_load(&q->head)) return 0;
    obs_frame *f = &q->slots[t % CAPACITY];
    memcpy(out, f, offsetof(obs_frame, samples) + f->count * sizeof(int16_t));
    atomic_store(&q->tail, t + 1);
    return 1;
}

void obs_destroy(observer *q) {
    sem_destroy(&q->ready);
    free(q);
}
