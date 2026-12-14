/* SPDX-License-Identifier: Apache-2.0 */
#include "i16_certified_head.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) {fprintf(stderr, "failed line %d\n", __LINE__); abort();} } while (0)
_Static_assert(sizeof(r1_i16_head) < 5300, "unexpected per-session scratch");
static r1_i16_head head;
static int8_t rows[R1_I16_CLASSES][R1_I16_HIDDEN];
static double scales[R1_I16_CLASSES], x[R1_I16_HIDDEN];
static float bias[R1_I16_CLASSES];
static uint32_t seed = 17;
static int sample(void) {
    seed = seed * 1664525u + 1013904223u;
    return (int)((seed >> 8) % 255) - 127;
}
static void check_all(void) {
    double best = -INFINITY;
    unsigned id = 0;
    for (unsigned j = 1; j < R1_I16_CLASSES; ++j) {
        if (j == 1027 || j == 1401 || j == 1462 || j == 2093) continue;
        double sums[4] = {0};
        for (unsigned i = 0; i < R1_I16_HIDDEN; ++i) sums[i%4] += x[i] * rows[j][i];
        double score = ((sums[0]+sums[1])+(sums[2]+sums[3]))*scales[j]+bias[j];
        if (score > best) { best = score; id = j; }
    }
    r1_i16_result result;
    CHECK(!r1_i16_step(&head, x, &result));
    CHECK(result.other_original_id == id && result.exact_other_max == best);
}
int main(void) {
    for (unsigned j = 0; j < R1_I16_CLASSES; ++j) {
        scales[j] = 0.03125;
        for (unsigned i = 0; i < R1_I16_HIDDEN; ++i) rows[j][i] = (int8_t)sample();
    }
    CHECK(!r1_i16_init(&head, &rows[0][0], scales, bias));
    check_all(); /* All equal. */
    for (unsigned j = 0; j < R1_I16_CLASSES; ++j) bias[j] = (float)j;
    CHECK(!r1_i16_init(&head, &rows[0][0], scales, bias));
    check_all(); /* Every successive non-keyword row wins. */
    for (unsigned j = 0; j < R1_I16_CLASSES; ++j) {
        bias[j] = sample()/7.0f;
        scales[j] = (128+sample())/3107.0;
    }
    CHECK(!r1_i16_init(&head, &rows[0][0], scales, bias));
    for (int k = 0; k < 128; ++k) {
        for (unsigned i = 0; i < R1_I16_HIDDEN; ++i) x[i] = ldexp(sample()/11.0, k%40 - 20);
        check_all();
    }
    memset(x, 0, sizeof x);
    x[0] = DBL_TRUE_MIN;
    check_all();
    x[0] = NAN;
    r1_i16_result result;
    CHECK(r1_i16_step(&head, x, &result) == R1_I16_NONFINITE);
    printf("head_bytes=%zu comparisons=131\n", sizeof head);
}
