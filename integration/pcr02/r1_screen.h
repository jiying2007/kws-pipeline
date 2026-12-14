/* SPDX-License-Identifier: Apache-2.0
 * Private event-only projection. Never expose these sparse scores to
 * frame observers or feature callers. The maximum uses original IDs. */
#include "i16_certified_head.h"
#include "r1_scores.h"
#ifdef PCR02_XIAO_SDK
#if !defined(PCR02_R1_COMPACT) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Selective XIAO requires little-endian compact scores"
#endif
#include "xiao.inc"
#include "r1_xiao.h"
#include <string.h>
_Static_assert(sizeof(double) == 8 && sizeof(xiao_data) == 282 * 8, "Expected two FP64 rows");
static double r1_xiao_weight(unsigned i) {
    double v;
    memcpy(&v, xiao_data + i * sizeof v, sizeof v);
    return v;
}
#endif
#if R1_K1_ORIGINAL
#include "r1_original.inc"
#include <string.h>
static float r1_original_value(unsigned i) {
    float value;
    memcpy(&value, r1_original_bytes + 4u*i, sizeof value);
    return value;
}
#endif
#if defined(PCR02_R1_AUDIT) || defined(PCR02_R1_PEAK_TRACE)
#include <stdio.h>
#endif

#if defined(PCR02_R1_PEAK_TRACE) || R1_WU_PAIR
/* Match the pinned par4 head, including the order of double additions. */
static double r1_wu_row(const r1dfsmn_model *m, const double *x, unsigned id) {
    const int8_t *row = m->qhead + (size_t)id * R1_I16_HIDDEN;
    double sums[4] = {0};
    for (unsigned i = 0; i < R1_I16_HIDDEN; ++i)
        sums[i % 4] += x[i] * (double)row[i];
    double dot = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    return dot * m->scales[id] + (double)m->biases[id];
}
#endif

static int screen_output(r1_i16_head *h, const r1dfsmn_model *m,
#if R1_K1_ORIGINAL
                         int original,
#endif
                         const double *x, double *y) {
    const unsigned *keep = r1_keep;
    r1_i16_result result;
    if (r1_i16_step(h, x, &result) != R1_I16_OK ||
        result.other_original_id >= R1DFSMN_OUTPUTS) return -1;
#ifdef PCR02_R1_COMPACT
    y[R1_OTHER] = result.exact_other_max;
    y[R1_OTHER_ID] = result.other_original_id;
    const int packed = 1;
#else
    const int packed = 0;
    for (unsigned i = 0; i < R1DFSMN_OUTPUTS; ++i) y[i] = -DBL_MAX;
    y[result.other_original_id] = result.exact_other_max;
#endif
    for (unsigned j = 0; j < 5; ++j) {
#if R1_K1_ORIGINAL
#if R1_K2_TERMINAL
        if (original == 2 && j == 4) {
            float value;
            double dot = 0;
            for (unsigned i = 0; i < R1_I16_HIDDEN; ++i) {
                memcpy(&value, r1_terminal_bytes + 4u*i, sizeof value);
                dot += x[i] * (double)value;
            }
            memcpy(&value, r1_terminal_bytes + 4u*R1_I16_HIDDEN, sizeof value);
            y[packed ? j : keep[j]] = dot + (double)value;
            continue;
        }
        if (original == 1 && j >= 3) {
#else
        if (original && j >= 3) {
#endif
            double dot = 0;
            for (unsigned i = 0; i < R1_I16_HIDDEN; ++i)
                dot += x[i] * (double)r1_original_value((j-3)*R1_I16_HIDDEN+i);
            y[j] = dot + (double)r1_original_value(2*R1_I16_HIDDEN+j-3);
            continue;
        }
#endif
        const float *row = m->precise_head + j * R1_I16_HIDDEN;
        double sum = 0.0;
        for (unsigned i = 0; i < R1_I16_HIDDEN; ++i) sum += x[i] * (double)row[i];
        y[packed ? j : keep[j]] = sum + (double)m->biases[keep[j]];
    }
#ifdef PCR02_R1_SECONDARY_STUDY
    extern void r1_secondary(const double *, double *, double, int);
    r1_secondary(x, y, result.exact_other_max, original);
#endif
#ifdef PCR02_XIAO_SDK
    double correction = r1_xiao_weight(140);
    for (unsigned i = 0; i < 140; ++i) correction += r1_xiao_weight(i) * x[i];
    y[3] += r1_xiao_adjust(y, result.exact_other_max, correction);
#endif
#ifdef PCR02_R1_HEAD_STUDY
    extern void r1_study(const double *, double *, double);
    r1_study(x, y, result.exact_other_max);
#endif
#if R1_WU_PAIR
    /* Skip all Wu rows when the strongest other is too far away. */
    const double target = r1_score(y,2093,packed);
    const int check_pair = target > y[0] && target >= result.exact_other_max &&
                           target - result.exact_other_max <= R1_WU_LIMIT;
    if (packed) y[R1_WU_SCORE] = -DBL_MAX;
    if (check_pair) {
        double noon = r1_wu_row(m,x,1164), house = r1_wu_row(m,x,1479);
        if (!isfinite(noon) || !isfinite(house)) return -1;
#if R1_WU_MAX || R1_WU_NOON
        double surname = r1_wu_row(m,x,1229);
        if (!isfinite(surname)) return -1;
        if (packed) y[R1_WU_SCORE] = r1_wu_competition(target,noon,surname,house);
#else
        if (packed) y[R1_WU_SCORE] = fmin(noon,house);
#endif
        else {
            y[1164] = noon;
            y[1479] = house;
#if R1_WU_MAX || R1_WU_NOON
            y[1229] = surname;
#endif
        }
    }
#endif
#ifdef PCR02_R1_REPEAT_STUDY
    extern int repeat_observe(const double *);
    const double scores[] = {y[0], r1_score(y,1027,packed), r1_score(y,1401,packed),
                             r1_score(y,1462,packed), r1_score(y,2093,packed),
                             result.exact_other_max};
    if (repeat_observe(scores)) return -1;
#endif
#ifdef PCR02_R1_PEAK_TRACE
    /* Blank, four keyword labels, and the exact strongest remaining
     * class suffice for target-path logit differences, not softmax. */
    fprintf(stderr, "R1_PATH %u %.17g %.17g %.17g %.17g %.17g %.17g\n",
            result.other_original_id, y[0], r1_score(y,1027,packed),
            r1_score(y,1401,packed), r1_score(y,1462,packed),
            r1_score(y,2093,packed), result.exact_other_max);
    double wo = r1_score(y,2093,packed);
    double wu[] = {r1_wu_row(m,x,1164), r1_wu_row(m,x,1229), r1_wu_row(m,x,1479)};
    fprintf(stderr, "R1_WU %.17g %.17g %.17g\n", wu[0], wu[1], wu[2]);
#ifdef PCR02_R1_WO_FEATURES
    /* One marker per frame. Only materialize features for winning WO. */
    fprintf(stderr, "R1_FEATURE");
    if (wo > y[0] && wo >= result.exact_other_max &&
        wo > r1_score(y,1027,packed) && wo > r1_score(y,1401,packed) &&
        wo > r1_score(y,1462,packed)) {
        for (unsigned i = 0; i < R1_I16_HIDDEN; ++i)
            fprintf(stderr, " %.17g", x[i]);
    }
    fputc('\n', stderr);
#endif
    if (wo > y[0] && wo >= result.exact_other_max)
        fprintf(stderr, "R1_WO %u %.6f %.6f\n", result.other_original_id,
                wo - result.exact_other_max, wo - y[0]);
#endif
#ifdef PCR02_R1_AUDIT
    double ref[R1DFSMN_OUTPUTS];
    affine_qhead(m, x, ref);
#if R1_WU_PAIR
    if (check_pair && (packed ? y[R1_WU_SCORE] != r1_wu_score(ref) :
                        (y[1164] != ref[1164] || y[1479] != ref[1479] ||
                         ((R1_WU_MAX || R1_WU_NOON) && y[1229] != ref[1229])))) return -1;
#endif
#ifdef PCR02_R1_PEAK_TRACE
    if (memcmp(&wu[0], &ref[1164], sizeof(double)) ||
        memcmp(&wu[1], &ref[1229], sizeof(double)) ||
        memcmp(&wu[2], &ref[1479], sizeof(double))) return -1;
#endif
    unsigned other = 1, best = 0, candidate = 0, j = 0;
    for (unsigned i = 0; i < R1DFSMN_OUTPUTS; ++i) {
        if (!isfinite(ref[i])) return -1;
        if (ref[i] > ref[best]) best = i;
        if (!packed && y[i] > y[candidate]) candidate = i;
        if (j < 5 && i == keep[j]) {
            if (memcmp(&ref[i], &y[packed ? j : i], sizeof(double))) return -1;
            ++j;
        } else if (ref[i] > ref[other]) other = i;
    }
    if (packed) {
        candidate = r1_packed_best(y);
        if (y[R1_OTHER_ID] != other || memcmp(&ref[other], &y[R1_OTHER], sizeof(double))) return -1;
    }
    if (best != candidate || other != result.other_original_id ||
        memcmp(&ref[other], &result.exact_other_max, sizeof(double))) return -1;
    fprintf(stderr, "R1_AUDIT %u %u %u\n", best, result.exact_rows, result.numeric_fallback);
#endif
    return 0;
}
