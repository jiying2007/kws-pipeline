#ifndef R1_K2_RECOVERY_H
#define R1_K2_RECOVERY_H

#include <math.h>
#include <stdint.h>

enum {
    R1_K2_HISTORY = 27,
    R1_K2_XIAO = 1,
    R1_K2_WEAK_WO = 2,
    R1_K2_WO = 4,
    R1_K2_OTHER = 8,
};

typedef struct {
    unsigned char frames[R1_K2_HISTORY];
} r1_k2_recovery;

static inline unsigned r1_k2_at(const r1_k2_recovery *state, uint64_t frame)
{
    return state->frames[frame % R1_K2_HISTORY];
}

static inline float r1_k2_wo_contrast(const float *logits)
{
    const float near = fmaxf(fmaxf(logits[1479], logits[1229]),
                            fmaxf(logits[1164], logits[2599]));
    return logits[2093] - near;
}

static inline int r1_k2_step(r1_k2_recovery *state, uint64_t frame, unsigned best,
                             const float *logits, int can_recover, uint64_t *first)
{
    const unsigned xiao = 1462, wo = 2093;
    const unsigned previous = frame ? r1_k2_at(state, frame - 1) : 0;
    const float contrast = r1_k2_wo_contrast(logits);
    unsigned flags = R1_K2_OTHER;
    if (best == xiao) {
        flags = R1_K2_XIAO;
    } else if (best == wo) {
        flags = R1_K2_WO;
    } else if (best == 0) {
        flags = contrast >= 4.0f && logits[0] - logits[wo] <= 1.5f ? R1_K2_WEAK_WO : 0;
    }
    state->frames[frame % R1_K2_HISTORY] = (unsigned char)flags;
    if (!can_recover || flags != R1_K2_WO || previous == R1_K2_WO || contrast < 6.0f) {
        return 0;
    }

    /* Walk back from the final WO peak. Other syllables stop the search. */
    const unsigned limit = frame < R1_K2_HISTORY ? (unsigned)frame : R1_K2_HISTORY - 1;
    unsigned clean = 0;
    while (clean < limit && r1_k2_at(state, frame - clean - 1) != R1_K2_OTHER) {
        ++clean;
    }
    for (unsigned last = 3; last <= 12 && last + 6 <= clean; ++last) {
        if (r1_k2_at(state, frame - last) != R1_K2_XIAO) {
            continue;
        }
        for (unsigned middle = 3; middle <= 14 && last + middle + 3 <= clean; ++middle) {
            if (r1_k2_at(state, frame - last - middle) != R1_K2_WEAK_WO) {
                continue;
            }
            const unsigned low = last > 8 ? last - 5 : 3;
            const unsigned high = last < 7 ? last + 5 : 12;
            for (unsigned leading = high; leading >= low; --leading) {
                const unsigned span = last + middle + leading;
                if (span <= clean && r1_k2_at(state, frame - span) == R1_K2_XIAO) {
                    *first = frame - span;
                    return 1;
                }
            }
        }
    }
    return 0;
}

#endif
