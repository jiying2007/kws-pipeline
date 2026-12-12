#ifndef KWS_GUARD_H
#define KWS_GUARD_H
#include <pair.h>
#ifdef __cplusplus
extern "C" {
static_assert(PAIR_WEIGHT_FLOATS==48024, "C/D packed weights required");
#else
_Static_assert(PAIR_WEIGHT_FLOATS==48024, "C/D packed weights required");
#endif
enum { GATE_FLOATS=4*32*20+2, TOTAL_FLOATS=PAIR_WEIGHT_FLOATS+GATE_FLOATS };
typedef struct {
    pair_state s;
    const float *model;
    pair_emit callback;
    void *user;
    int16_t samples[3200];
    unsigned pos,ready;
    double floor;
    unsigned raw[2],accepted[2];
    /* The rest of the state is private, except for cumulative diagnostics. */
    double candidate[20],quiet[20];
    unsigned quiet_n;
    uint64_t overlong, candidates, conflicts, floor_updates, finished;
    uint64_t max_buffered_lag_samples;
    double last_floor;
    uint64_t voiced_holds; /* Upward estimator windows vetoed by periodicity. */
} guard;
/* Output time is the logical endpoint, including any final padding.
 * During upward noise estimation up to 19 prior hops (190 ms) can be held.
 * max_buffered_lag_samples records internal holdback at callbacks and
 * excludes host input chunk buffering, CPU time and downstream queues.
 * Recompile both caller and implementation. State size changed.
 * guard_init clears cumulative counters, guard_finish flushes and resets
 * the stream clock and noise estimator, keeping counters for inspection. */
void guard_init(guard *g,const float *model,pair_emit emit,void *user);
void guard_feed(guard *g,const int16_t *x,size_t n);
void guard_finish(guard *g);
void gate_feature(const float *z,int n,float *out);
float gate_cost(const float *a,const float *b);
#ifdef __cplusplus
}
#endif
#endif
