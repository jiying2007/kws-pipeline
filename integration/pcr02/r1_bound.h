/* SPDX-License-Identifier: Apache-2.0 */
#ifndef PCR02_R1_BOUND_H
#define PCR02_R1_BOUND_H
#include <float.h>
#include <stdint.h>
#include <string.h>

#if !defined(__STDC_IEC_559__) || !defined(__FLOAT_WORD_ORDER__) || \
    __FLOAT_WORD_ORDER__ != __BYTE_ORDER__
#error "PCR02 fast bounds require native IEEE-754 word order"
#endif
_Static_assert(sizeof(double) == sizeof(uint64_t) && DBL_MANT_DIG == 53 &&
               DBL_MAX_EXP == 1024 && FLT_RADIX == 2, "binary64 required");

/* The checked error includes a positive 1e-6 floor. */
static inline double r1_error_up(double error) {
    uint64_t bits;
    memcpy(&bits, &error, sizeof bits);
    ++bits;
    memcpy(&error, &bits, sizeof bits);
    return error;
}

/* Finite upper sum strictly below DBL_MAX, finite best or initial -inf.
 * nextafter(sum, +inf) <= best iff sum < best, including signed zeros. */
static inline int r1_skip_row(double sum, double best) {
    return sum < best;
}
#endif
