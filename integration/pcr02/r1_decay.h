/* Causal log-energy envelope experiment for the R1 10 ms feature hop. */
#ifndef PCR02_R1_DECAY_H
#define PCR02_R1_DECAY_H
typedef struct { double peak[80]; } r1_decay;

static inline void r1_decay_apply(r1_decay *state, double row[80]) {
    for (unsigned i = 0; i < 80; ++i) {
        const double x = row[i];
        const double envelope = state->peak[i] - 0.2;
        state->peak[i] = x > envelope ? x : envelope;
        if (state->peak[i] < 0) state->peak[i] = 0;
        /* Leave low energy bins, rising edges and digital silence intact.
         * Suppress a falling tail by at most two natural log units. */
        const double excess = envelope - x - 1.5;
        if (x > 2 && excess > 0)
            row[i] -= excess > 2 ? 2 : excess;
    }
}
#endif
