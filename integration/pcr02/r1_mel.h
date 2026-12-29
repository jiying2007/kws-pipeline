/* SPDX-License-Identifier: Apache-2.0
 * Private R1 stream frontend. Input bytes have already passed the SDK hash check. */
#ifndef PCR02_R1_MEL_H
#define PCR02_R1_MEL_H
#include "../common/r1_compact_mel.h"
#include <float.h>
#include <math.h>

/* Only the event stream may substitute a silent log-Mel row. Keep the
 * unmodified input for repeat detection and never skip a network step. */
static inline int r1_silent_row(const r1_mel_bank *s, const int16_t *pcm, double *out) {
    if (!s || !pcm || !out || s->magic != R1_MEL_MAGIC) return 0;
#ifdef PCR02_R1_ZERO_MEL
    for (unsigned i = 0; i < 400; ++i)
        if (pcm[i]) return 0;
#else
    unsigned used = 0;
    for (unsigned i = 0; i < 400; ++i) {
        int v = pcm[i];
        if (!v) continue;
        if (used || v < -1 || v > 1) return 0;
        used = 1;
    }
#endif
    const double silence = log(FLT_EPSILON);
    for (unsigned i = 0; i < 80; ++i) out[i] = silence;
    return 1;
}

#endif
