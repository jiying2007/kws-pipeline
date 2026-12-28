#ifndef R1_SHERPA_WORKER_H
#define R1_SHERPA_WORKER_H

#include "r1_sherpa_pcm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct r1_sherpa_worker r1_sherpa_worker;
enum { R1_SHERPA_WORKER_SLOTS = 16 };
typedef void (*r1_sherpa_worker_notify)(void *user);

typedef struct {
    unsigned queued, processed, dropped_input, dropped_results, restarts;
    int failed;
} r1_sherpa_worker_stats;

/* One capture owner calls offer, take and close. The worker exclusively uses
 * the borrowed spotter until close joins the thread. The optional notification
 * runs on the worker after publishing a result and may wake the capture owner. */
r1_sherpa_worker *r1_sherpa_worker_create(const SherpaOnnxKeywordSpotter *spotter,
    r1_sherpa_worker_notify notify, void *user);

/* Copies one committed packet of up to 3072 PCM16LE bytes. Returns 0 on
 * queueing, 1 on overflow, or -1 for invalid input or an unavailable worker.
 * A gap restarts review at the first packet after the gap, without padding. */
int r1_sherpa_worker_offer(r1_sherpa_worker *worker, const r1_adla_capture_span *span,
    const void *pcm, size_t bytes);

#ifdef R1_ADLA_RESEARCH_SHERPA_BOUNDED_GATE
/* Admit one rewind packet and reset auxiliary state on the worker thread.
 * The same capture owner drains results first. Returns 1 while prior input
 * or output is outstanding, without consuming the span or counting a drop.
 * A new auxiliary session may replay PCM within the current capture epoch. */
int r1_sherpa_worker_try_restart(r1_sherpa_worker *worker, const r1_adla_capture_span *span,
    const void *pcm, size_t bytes);
#endif

/* Nonblocking snapshot of accepted results. The capture owner sorts the
 * returned batch by acoustic end and applies its native epoch and deadline. */
size_t r1_sherpa_worker_take(r1_sherpa_worker *worker,
    r1_sherpa_pcm_event events[R1_SHERPA_WORKER_SLOTS]);
r1_sherpa_worker_stats r1_sherpa_worker_get_stats(const r1_sherpa_worker *worker);

/* Join off the capture feed path. A real EOF may drain and finish, while
 * ordinary shutdown discards pending PCM. Results can be read after close. */
int r1_sherpa_worker_close(r1_sherpa_worker *worker, int drain);
void r1_sherpa_worker_destroy(r1_sherpa_worker *worker);

#ifdef __cplusplus
}
#endif
#endif
