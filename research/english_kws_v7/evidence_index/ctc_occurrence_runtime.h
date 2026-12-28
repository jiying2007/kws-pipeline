#ifndef KWS_CTC_OCCURRENCE_RUNTIME_H
#define KWS_CTC_OCCURRENCE_RUNTIME_H
#include <stddef.h>
#include <stdint.h>
typedef struct {
    size_t states, classes;
    const uint16_t *dest;
    double *prev, *next;
    double accepted;
} kws_occurrence_state;
/* Caller owns table and two states*classes double buffers for full lifetime.
 * dest[s*(classes-1)+(c-1)] is next nonaccepting state or states (accept).
 * Return 0 on success, -1 on invalid input. No allocation during streaming. */
int kws_occurrence_init(kws_occurrence_state *s, size_t states, size_t classes,
                        const uint16_t *dest, double *prev, double *next);
int kws_occurrence_step(kws_occurrence_state *s, const double *prob, double *accepted);
int kws_occurrence_frames(kws_occurrence_state *s, const double *probs, size_t frames, double *out);
#endif
