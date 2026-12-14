/* SPDX-License-Identifier: Apache-2.0 */
#ifndef PCR02_R1_SCORES_H
#define PCR02_R1_SCORES_H
#include <math.h>
#include <float.h>

#ifndef R1_WU_MARGIN
#define R1_WU_MARGIN 0
#endif

enum { R1_OTHER = 5, R1_OTHER_ID,
#if R1_WU_PAIR
       R1_WU_SCORE,
#endif
       R1_PACKED_COUNT };
static const unsigned r1_keep[] = {0, 1027, 1401, 1462, 2093};

#if R1_WU_PAIR
#if R1_WU_MAX || R1_WU_NOON
#define R1_WU_LIMIT 3.0
static inline double r1_wu_competition(double wo, double noon, double surname, double house) {
#if R1_WU_NOON
    /* Preserve the original pair veto even if noon does not win. */
    if (wo - fmin(noon,house) <= (R1_WU_MARGIN ? 1.5 : 1.0)) return wo;
    return noon > surname && noon > house ? noon : -DBL_MAX;
#else
    (void)wo;
    return fmax(surname,fmax(noon,house));
#endif
}
static inline double r1_wu_score(const double *scores) {
    return r1_wu_competition(scores[2093],scores[1164],scores[1229],scores[1479]);
}
#else
#define R1_WU_LIMIT 1.0
#define r1_wu_score(scores) fmin((scores)[1164], (scores)[1479])
#endif
#endif

/* The private projection carries five fixed classes, the strongest
 * remaining class, and its original ID (exactly representable). */
static inline double r1_score(const double *y, unsigned id, int packed) {
    if (!packed) return y[id];
    for (unsigned j = 0; j < R1_OTHER; ++j)
        if (r1_keep[j] == id) return y[j];
    return y[R1_OTHER_ID] == id ? y[R1_OTHER] : NAN;
}

static inline unsigned r1_packed_best(const double *y) {
    unsigned best = 0;
    for (unsigned j = 1; j < R1_OTHER; ++j)
        if (y[j] > y[best]) best = j;
    unsigned other = (unsigned)y[R1_OTHER_ID];
    if (y[R1_OTHER] > y[best] ||
        (y[R1_OTHER] == y[best] && other < r1_keep[best])) return other;
    return r1_keep[best];
}
#endif
