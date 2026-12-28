/* SPDX-License-Identifier: Apache-2.0 */
#ifndef R1_WO_MARGIN_H
#define R1_WO_MARGIN_H

#include <math.h>

static inline unsigned r1_wo_margin_token(const float *logits, unsigned count, unsigned best)
{
    /* Fixed Mandarin R1 vocabulary. The caller has checked all logits. */
    const unsigned wo = 2093;
    if (best != wo) {
        return best;
    }
    const float competitor = fmaxf(fmaxf(logits[1479], logits[1229]),
                                  fmaxf(logits[1164], logits[2599]));
    if ((double)logits[wo] - competitor >= 3.0) {
        return best;
    }
    best = 0;
    for (unsigned i = 1; i < count; ++i) {
        if (i != wo && logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

#endif
