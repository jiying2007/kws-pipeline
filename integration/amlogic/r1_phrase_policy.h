#ifndef R1_PHRASE_POLICY_H
#define R1_PHRASE_POLICY_H

#include "fsmn_detector.h"
#include "r1_k2_recovery.h"

typedef struct {
    r1_k2_recovery recovery;
    int preceding_wo_evidence;
#ifdef R1_ADLA_RESEARCH_K2_WEAK_LONG_JOIN
    unsigned char weak_peak[FSMN_KEYWORD_SPAN_FRAMES + 1];
#endif
} r1_phrase_policy;

#ifdef R1_ADLA_RESEARCH_K2_WEAK_LONG_JOIN
static inline int r1_k2_weak_peak(unsigned best, const float *logits)
{
    if (best != 1462 && best != 2093)
        return 0;
    const float margin = best == 1462 ? 3.0f : 2.0f;
    for (unsigned i = 0; i < FSMN_VOCABULARY_SIZE; ++i) {
        if (i != best && logits[best] - logits[i] < margin)
            return 1;
    }
    return 0;
}
#endif

static inline int r1_phrase_step(fsmn_detector *detector, r1_phrase_policy *policy,
                                 uint64_t frame, unsigned best, const float *logits,
                                 uint64_t *first)
{
    const uint64_t k1_allowed = detector->next_allowed[0];
    const uint64_t k2_allowed = detector->next_allowed[1];
    int keyword = fsmn_detector_step(detector, frame, best);
    if (keyword < 0) {
        return keyword;
    }

    const float contrast = r1_k2_wo_contrast(logits);
    const int confirmed = contrast >= 3.0f ||
        (keyword == 1 && policy->preceding_wo_evidence);
    /* Accept evidence only from the immediately preceding blank frame. */
    policy->preceding_wo_evidence = best == 0 && contrast >= 3.0f &&
        logits[0] - logits[2093] <= 1.5f;
    *first = detector->token_frames[0];
    if (keyword && !confirmed) {
        /* Keep the observed tokens, but spend cooldown only on delivery. */
        detector->next_allowed[keyword - 1] = keyword == 1 ? k1_allowed : k2_allowed;
        keyword = 0;
    }
#ifdef R1_ADLA_RESEARCH_K2_REPETITION_GAP
    if (keyword == 2) {
        const uint64_t *peaks = detector->token_frames;
        const uint64_t middle_gap = peaks[2] - peaks[1];
        const uint64_t first_pair_gap = peaks[1] - peaks[0];
        const uint64_t last_pair_gap = peaks[3] - peaks[2];
        /* Two widely separated pairs can belong to different utterances. */
        if (middle_gap > 40 && middle_gap > first_pair_gap + 8 && first_pair_gap > last_pair_gap + 8) {
            detector->next_allowed[1] = k2_allowed;
            keyword = 0;
        }
    }
#endif
#ifdef R1_ADLA_RESEARCH_K2_WEAK_LONG_JOIN
    const unsigned slots = sizeof policy->weak_peak;
    policy->weak_peak[frame % slots] = r1_k2_weak_peak(best, logits);
    if (keyword == 2) {
        const uint64_t *peaks = detector->token_frames;
        if (peaks[2] - peaks[1] >= 36 &&
            policy->weak_peak[peaks[0] % slots] && policy->weak_peak[peaks[1] % slots]) {
            detector->next_allowed[1] = k2_allowed;
            keyword = 0;
        }
    }
#endif
    if (r1_k2_step(&policy->recovery, frame, best, logits,
                   !keyword && frame >= detector->next_allowed[1], first)) {
        detector->next_allowed[1] = frame + FSMN_REFRACTORY_FRAMES;
        keyword = 2;
    }
#ifdef R1_ADLA_RESEARCH_K1_GREETING_GAP
    if (keyword == 1) {
        const uint64_t *peaks = detector->token_frames;
        const uint64_t greeting_gap = peaks[2] - peaks[1];
        const uint64_t ending_gap = peaks[3] - peaks[2];
        /* An isolated greeting can join a later "xiao wo" across a pause. */
        if (greeting_gap > 16 && greeting_gap > ending_gap + 8) {
            detector->next_allowed[0] = k1_allowed;
            keyword = 0;
        }
    }
#endif
    return keyword;
}

#endif
