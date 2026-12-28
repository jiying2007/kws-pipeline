#ifndef KWS_MULTISTART_QUERY_H
#define KWS_MULTISTART_QUERY_H
#include <stddef.h>
/* Exact normalized stay/advance search of all starts in the last W ticks.
 * All storage is caller-owned: W*S state floats, W log-count floats, W
 * output floats per push. Output[age-1] is -INFINITY if unreachable.
 * No score merging across ages, no allocations or end-of-stream padding. */
typedef struct {
    float *rows, *counts;
    size_t states, window, cursor, live;
} kws_mq_ring;
int kws_mq_ring_init(kws_mq_ring *r, float *rows, size_t row_cap,
                     float *counts, size_t count_cap, size_t states, size_t window);
int kws_mq_ring_push(kws_mq_ring *r, const float *local, size_t n,
                     float *scores, size_t score_cap);
#endif
