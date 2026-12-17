#ifndef IFORD_COMPETITION_H
#define IFORD_COMPETITION_H
#include <string.h>
#include "competition_weights.h"

/* Causal frame classifier. No word history, decoder state or lookahead. */
enum { COMP_DIM=32, COMP_FRAMES=12, COMP_N=COMP_DIM*COMP_FRAMES };
_Static_assert(sizeof competition_weights == COMP_N*sizeof(float), "invalid acoustic head");
_Static_assert(sizeof competition_centers == 12*COMP_N*sizeof(float), "invalid prototype bank");
typedef struct {
    float history[COMP_N];
    unsigned next, filled, active, other;
} competition_state;

static inline int competition_step(competition_state *s, const float *x, const float *scores) {
    memcpy(s->history+s->next, x, COMP_DIM*sizeof(float));
    s->next = (s->next+COMP_DIM)%COMP_N;
    if (s->filled<COMP_FRAMES) ++s->filled;
    for (unsigned k=0; k<4; ++k) if (!(scores[4]>scores[k])) {
        s->active=s->other=0;
        return 0;
    }
    /* Use one class per contiguous CTC emission. Reclassifying its middle
     * could split a single onset and create another high-confidence path. */
    if (s->active) return s->other;
    s->active=1;
    if (s->filled<COMP_FRAMES) return 0;
    float z=competition_bias, norm=0;
    for (unsigned j=0; j<COMP_N; ++j) {
        float value=s->history[(j+s->next)%COMP_N];
        z+=value*competition_weights[j];
        norm+=value*value;
    }
    /* Reject out-of-domain predictions without evaluating a square root. */
    if (!(z>=5.f && norm>0)) return 0;
    for (unsigned k=0; k<12; ++k) {
        float dot=0;
        for (unsigned j=0; j<COMP_N; ++j)
            dot+=s->history[(j+s->next)%COMP_N]*competition_centers[k*COMP_N+j];
        if (dot>0 && dot*dot>=.86f*.86f*norm) {
            s->other=1;
            return 1;
        }
    }
    return 0;
}
#endif
