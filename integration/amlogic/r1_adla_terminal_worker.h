#ifndef R1_ADLA_TERMINAL_WORKER_H
#define R1_ADLA_TERMINAL_WORKER_H

#include "fsmn_sdk.h"

typedef struct r1_adla_terminal_worker r1_adla_terminal_worker;
enum r1_adla_terminal_decision { R1_TERMINAL_UNAVAILABLE, R1_TERMINAL_KEEP, R1_TERMINAL_VETO };
typedef struct {
    uint64_t segment, frame, submitted_ns, started_ns, finished_ns;
} r1_adla_terminal_timing;

r1_adla_terminal_worker *r1_adla_terminal_worker_create(void);
void r1_adla_terminal_worker_destroy(r1_adla_terminal_worker *worker);
size_t r1_adla_terminal_worker_bytes(void);
int r1_adla_terminal_worker_offer(r1_adla_terminal_worker *worker, const fsmn_event *key,
                                  const int16_t *pcm, size_t samples, size_t acoustic_end);
int r1_adla_terminal_worker_offer_spans(r1_adla_terminal_worker *worker, const fsmn_event *key,
    const int16_t *head, size_t head_samples, const int16_t *tail, size_t tail_samples,
    size_t acoustic_end);
enum r1_adla_terminal_decision r1_adla_terminal_worker_take(r1_adla_terminal_worker *worker,
    const fsmn_event *key);
void r1_adla_terminal_worker_timing(r1_adla_terminal_worker *worker, r1_adla_terminal_timing *timing);
uint64_t r1_adla_terminal_now_ns(void);

#endif
