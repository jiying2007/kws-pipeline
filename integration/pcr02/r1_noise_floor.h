/* Independent per-stream experiment on 10 ms log-mel frames. */
#ifndef PCR02_R1_NOISE_FLOOR_H
#define PCR02_R1_NOISE_FLOOR_H
typedef struct {
    double estimate[16];
    unsigned warm;
} r1_noise_floor;

static inline void r1_noise_apply(r1_noise_floor *state, double row[80]) {
    double peak = row[0];
    for (unsigned i = 1; i < 16; ++i)
        if (row[i] > peak) peak = row[i];
    /* Do not initialize the estimate from digital silence. */
    if (peak < 0) {
        state->warm = 0;
        return;
    }
    for (unsigned i = 0; i < 16; ++i) {
        double x = row[i];
        double floor = state->warm ? state->estimate[i] : x;
        double delta = x - floor;
        state->estimate[i] = floor + delta * (delta > 0 ? 0.025 : 0.25);
        if (state->warm >= 10 && floor > 18 && delta < 3) {
            double cut = delta <= 0 ? 3 : 3 - delta;
            row[i] -= (cut < floor - 18 ? cut : floor - 18) / 3;
        }
    }
    if (state->warm < 10) ++state->warm;
}
#endif
