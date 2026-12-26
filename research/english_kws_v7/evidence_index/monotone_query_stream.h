#ifndef KWS_MONOTONE_QUERY_STREAM_H
#define KWS_MONOTONE_QUERY_STREAM_H
#include <stddef.h>
/* Caller owns state with >= states floats. Fixed explicit window, no
 * allocation/reset/sliding search. Scores are log-mean-exp ordered alignment
 * energies, not calibrated probabilities. */
typedef struct {
    float *state;
    size_t states, max_ticks, ticks;
    float log_count;
} kws_mq_stream;
int kws_mq_init(kws_mq_stream *s, float *state, size_t capacity,
                size_t states, size_t max_ticks);
/* 1 ready, 0 not enough observed frames, -1 invalid/exhausted. */
int kws_mq_push(kws_mq_stream *s, const float *local, size_t n, float *score);
#endif
