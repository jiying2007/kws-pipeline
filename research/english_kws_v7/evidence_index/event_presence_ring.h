#ifndef KWS_EVENT_PRESENCE_RING_H
#define KWS_EVENT_PRESENCE_RING_H
#include <stddef.h>
#define KWS_PRESENCE_DIM 48
#define KWS_PRESENCE_MAX_AGE 35
typedef struct {
    double dot[KWS_PRESENCE_MAX_AGE];
    size_t cursor, live;
} kws_presence_ring;
void kws_presence_reset(kws_presence_ring *s);
/* All ages at the current tick. No output depends on future ticks.
 * Caller supplies finite 48-dimensional hidden vector and fixed weights.
 * Returns live ages or 0 for invalid input; reset on failure before reuse.
 */
size_t kws_presence_push(kws_presence_ring *s,const float *hidden,const float *weight,float bias,float *out);
#endif
