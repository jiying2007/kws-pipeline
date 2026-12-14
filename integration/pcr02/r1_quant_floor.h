/* SPDX-License-Identifier: Apache-2.0
 * Expected periodogram of white PCM rounding error, variance 1/12 LSB^2.
 * Approximation ignores frame mean removal. Window endpoints are zero. */
#ifndef PCR02_R1_QUANT_FLOOR_H
#define PCR02_R1_QUANT_FLOOR_H
#include "r1_mel.h"
#include <float.h>

static inline void r1_quant_init(const r1_mel_bank *s, double floor_log[80]) {
    double norm = 0, lag = 0;
    for (unsigned i = 1; i < 400; ++i) {
        norm += s->povey[i] * s->povey[i];
        lag += s->povey[i] * s->povey[i-1];
    }
    for (unsigned m = 0; m < 80; ++m) {
        unsigned k = s->first[m];
        double sum = 0;
        for (unsigned j = s->offset[m]; j < s->offset[m+1]; ++j, ++k) {
            double angle = (6.283185307179586 / 512) * k;
            double power = (1 + 0.97*0.97)*norm - 2*0.97*lag*cos(angle);
            sum += s->weights[j]*power;
        }
        floor_log[m] = log(fmax(FLT_EPSILON, sum / 12));
    }
}

static inline void r1_quant_apply(const double floor_log[80], double row[80]) {
    for (unsigned m = 0; m < 80; ++m)
        if (row[m] < floor_log[m]) row[m] = floor_log[m];
}

#ifdef PCR02_R1_ZERO_MEL
/* Only substitute after ten consecutive 25 ms frames, spaced by 10 ms.
 * Nonzero frames still use the original filter bank without clipping. */
static inline int r1_sustained_zero(const r1_mel_bank *bank, const int16_t *pcm,
                                    double *row, const double floor_log[80], unsigned *run) {
    if (!r1_silent_row(bank, pcm, row)) {
        *run = 0;
        return 0;
    }
    if (*run < 10) ++*run;
    if (*run == 10) memcpy(row, floor_log, 80*sizeof(double));
    return 1;
}
#endif
#endif
