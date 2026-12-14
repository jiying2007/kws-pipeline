/* SPDX-License-Identifier: Apache-2.0
 * Research-only extension of the pinned R1 CTC detector. Keep its clock,
 * blank handling and token collapse unchanged. */
#define fsmn_detector_step r1_original_step
#include "fsmn_detector.c"
#undef fsmn_detector_step
#include "r1_k2_pair.h"

#ifdef PCR02_RETRY_GAP_STUDY
unsigned retry_k2_gap_limit(void);
#else
static inline unsigned retry_k2_gap_limit(void) { return 22u; }
#endif

#if R1_K2_SLOW
static int slow_k2_fits(const uint64_t *frames) {
    uint64_t first = frames[1] - frames[0], last = frames[3] - frames[2];
    uint64_t gap = frames[2] - frames[1];
    /* Only for four exact peaks. Both pairs must be prolonged, with
     * little tempo drift. Never stretch the blank or repair paths. */
    uint64_t shorter = first < last ? first : last;
    return shorter >= 9 && (first > last ? first - last : last - first) <= 2 &&
           gap <= 36 && gap <= 3 * shorter;
}
#endif

int fsmn_detector_step(fsmn_detector *d, uint64_t frame, uint32_t token) {
    if (!d) return -1;
#if R1_K1_GAP || R1_K2_GAP || R1_FAST_REPEAT
    const uint64_t previous_limit[2] = {d->next_allowed[0], d->next_allowed[1]};
#endif
#if R1_FAST_REPEAT
    /* Only the original exact detector can use the early window. Its
     * four-token suffix after WO starts at the oldest of the last three
     * stored peaks. Require a separate onset at least 10 frames later. */
    if (token == 2093 && d->used >= 3 && d->used <= 4) {
        const uint64_t start = d->token_frames[d->used - 3];
        for (unsigned k = 0; k < 2; ++k) {
            const uint64_t end = previous_limit[k];
            const unsigned advance = (R1_K2_RAPID && k == 1) ? 20u : 10u;
            if (end >= FSMN_REFRACTORY_FRAMES && frame < end &&
                end - frame <= advance && start >= end - FSMN_REFRACTORY_FRAMES + 10)
                d->next_allowed[k] = frame;
        }
    }
#endif
    int word = r1_original_step(d, frame, token);
#if R1_FAST_REPEAT
    for (int k = 0; k < 2; ++k)
        if (word != k + 1) d->next_allowed[k] = previous_limit[k];
#endif
#if R1_K1_GAP || R1_K2_GAP
    if ((R1_K1_TAIL_LIMIT && word == 1 && frame - d->token_frames[2] > 20u) ||
        (R1_K1_GAP && word == 1 &&
         d->token_frames[2] - d->token_frames[1] > R1_K1_LIMIT) ||
        (R1_K2_GAP && word == 2 &&
         ((d->token_frames[2] - d->token_frames[1] > retry_k2_gap_limit()
#if R1_K2_SLOW
           && !slow_k2_fits(d->token_frames)
#endif
          ) ||
          !r1_k2_pairs_fit(d->token_frames[1] - d->token_frames[0],
                           frame - d->token_frames[2])))) {
        /* A rejected prefix must neither impose cooldown nor erase the
         * possible first pair of a subsequent repeated word. */
        d->next_allowed[word - 1] = previous_limit[word - 1];
        return 0;
    }
#endif
#if R1_DISJOINT
    /* Leave token_frames intact for the SDK callback's first_token_frame. */
    if (word > 0) d->used = 0;
#endif
    return word;
}
