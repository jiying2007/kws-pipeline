/* SPDX-License-Identifier: Apache-2.0 */
#ifndef PCR02_R1_K2_PAIR_H
#define PCR02_R1_K2_PAIR_H
#include <stdint.h>

/* Gaps between peak onsets, in 30 ms steps. */
static inline int r1_k2_pairs_fit(uint64_t first, uint64_t last) {
#if R1_K2_RHYTHM
    if ((first > last ? first - last : last - first) > 6) return 0;
#endif
    return !R1_K2_PAIR_LIMIT || (first <= 16 && last <= 16);
}
#endif
