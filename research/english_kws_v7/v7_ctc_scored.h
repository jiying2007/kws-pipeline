#ifndef ENGLISH_V7_CTC_SCORED_H
#define ENGLISH_V7_CTC_SCORED_H

#include <stddef.h>
#include <stdint.h>
#include "v7_ctc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* New research decoder. The historical greedy API and its ABI are unchanged.
 * Each window sums every legal CTC alignment of (1,2,3). Its score is
 * (log P(1,2,3) - log P(all blank)) / window_frames, in natural logs.
 * Completion also requires log P(1,2,3) - log P(empty OR 1 OR 1,2)
 * >= min_complete_margin. Neither reference is a general speech filler.
 * Windows are bounded; this does NOT impose the legacy per-token gap rule.
 * All settings must be calibrated on a separately registered data partition.
 */
#define EN_V7_CTC_SCORED_MAX_WINDOW 256u
#define EN_V7_CTC_SCORED_HOP 160u

typedef struct {
    uint32_t min_window_frames;
    uint32_t max_window_frames;
    uint64_t cooldown_samples;
    double score_threshold;
    double min_complete_margin;
} en_v7_ctc_scored_parameters;

typedef struct {
    uint32_t detected;
    uint32_t keyword_id;
    uint64_t available_after_sample;
    uint32_t score_available; /* at least one complete-dominant legal window */
    uint32_t window_frames;
    uint64_t window_first_frame_sample; /* evidence clock, NOT acoustic start */
    double score;
    double complete_margin;
} en_v7_ctc_scored_event;

typedef struct {
    uint32_t magic, keyword_id, clock_initialized, after_discontinuity;
    uint32_t window_count;
    en_v7_ctc_scored_parameters parameters;
    uint64_t last_sample, cooldown_until, event_count;
    /* Relative to the same window's all-blank likelihood. This avoids loss
     * of precision from subtracting accumulated log-softmax probabilities. */
    double paths[EN_V7_CTC_SCORED_MAX_WINDOW][7];
} en_v7_ctc_scored_state;

size_t en_v7_ctc_scored_state_bytes(void);
int en_v7_ctc_scored_validate(const en_v7_ctc_scored_parameters *parameters);
int en_v7_ctc_scored_init(en_v7_ctc_scored_state *state, uint32_t keyword_id,
                          const en_v7_ctc_scored_parameters *parameters);
int en_v7_ctc_scored_reset(en_v7_ctc_scored_state *state);
int en_v7_ctc_scored_discontinuity(en_v7_ctc_scored_state *state, uint64_t next_sample);
/* Exactly 160 samples between adjacent frames; declare gaps explicitly.
 * Invalid input does not mutate either state or event. No allocation or I/O.
 * On an event, clear all partial paths. Cooldown frames cannot seed a future
 * event, so every threshold must replay this whole state machine. */
int en_v7_ctc_scored_accept(en_v7_ctc_scored_state *state, const float logits[4],
                            uint64_t available_after_sample, en_v7_ctc_scored_event *event);
#ifdef __cplusplus
}
#endif

#endif
