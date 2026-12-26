#ifndef KWS_CAUSAL_INTERVAL_DTW_C11_H
#define KWS_CAUSAL_INTERVAL_DTW_C11_H
#include <stddef.h>
#include <stdint.h>
typedef struct {
    double *acc;
    uint16_t *steps;
    size_t max_ticks, template_len, live;
} kws_dtw_state;
/* Double cumulative costs avoid near-tie path-length flips from FP32 summation.
 * Storage capacity in cells, both double and uint16_t arrays. Zero on invalid sizes. */
size_t kws_dtw_cells(size_t max_ticks, size_t template_len);
int kws_dtw_init(kws_dtw_state *s, double *acc, uint16_t *steps,
                 size_t capacity, size_t max_ticks, size_t template_len);
int kws_dtw_reset(kws_dtw_state *s);
/* Costs must be finite [0,2] cosine distances; out has max_ticks entries.
 * Input/output/state buffers must not overlap. Invalid input leaves state intact. */
int kws_dtw_push(kws_dtw_state *s, const float *cost, size_t n,
                 float *out, size_t out_n);
#endif
