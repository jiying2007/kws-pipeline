#ifndef ENGLISH_V7_CTC_PATH_MEAN_H
#define ENGLISH_V7_CTC_PATH_MEAN_H

#include <stddef.h>
#include <stdint.h>

/* Independent mathematical score component; no audio or model loader.
 * Do not load historical score identities, working points or binary bindings.
 * Counting paths removes only their combinatorial baseline; it does not
 * guarantee rejection of arbitrary constant nonblank bias or word selectivity.
 */
#define EN_V7_CTC_PATH_MEAN_IDENTITY "ctc-path-mean-score-v1"
#define EN_V7_CTC_PATH_MEAN_MAX_WINDOW 256u
#define EN_V7_CTC_PATH_MEAN_HOP 160u

enum en_v7_ctc_path_mean_status {
    EN_V7_CTC_PATH_MEAN_OK = 0,
    EN_V7_CTC_PATH_MEAN_INVALID = -1,
    EN_V7_CTC_PATH_MEAN_CLOCK = -2,
    EN_V7_CTC_PATH_MEAN_NONFINITE = -3
};

typedef struct {
    uint32_t min_window_frames;
    uint32_t max_window_frames;
    uint64_t cooldown_samples;
    double score_threshold;     /* Mandatory, finite and strictly positive. */
    double min_complete_margin; /* Mandatory, finite and nonnegative. */
} en_v7_ctc_path_mean_parameters;

typedef struct {
    uint32_t detected;
    uint32_t keyword_id;
    uint64_t available_after_sample;
    uint32_t score_available;
    uint32_t window_frames;
    uint64_t window_first_frame_sample; /* Evidence clock, not acoustic onset. */
    double score;
    double complete_margin;
} en_v7_ctc_path_mean_event;

typedef struct {
    uint32_t magic, keyword_id, clock_initialized, after_discontinuity;
    uint32_t window_count;
    en_v7_ctc_path_mean_parameters parameters;
    uint64_t last_sample, cooldown_until, event_count;
    /* Relative to the same window's unique all-blank path. */
    double paths[EN_V7_CTC_PATH_MEAN_MAX_WINDOW][7];
} en_v7_ctc_path_mean_state;

size_t en_v7_ctc_path_mean_state_bytes(void);
/* Counts are exact uint64 before conversion to double and log:
 * full = C(n+3,6), partial = 1+C(n+1,2)+C(n+2,4), n in [0,256].
 * Invalid input leaves output pointers untouched. */
int en_v7_ctc_path_mean_counts(uint32_t n, uint64_t *full, uint64_t *partial);
int en_v7_ctc_path_mean_validate(const char *decoder_identity,
                                const en_v7_ctc_path_mean_parameters *parameters);
int en_v7_ctc_path_mean_init(en_v7_ctc_path_mean_state *state,
                            const char *decoder_identity, uint32_t keyword_id,
                            const en_v7_ctc_path_mean_parameters *parameters);
int en_v7_ctc_path_mean_reset(en_v7_ctc_path_mean_state *state);
int en_v7_ctc_path_mean_discontinuity(en_v7_ctc_path_mean_state *state,
                                     uint64_t next_sample);
/* Four finite float logits in blank/1/2/3 order; adjacent clocks differ by
 * exactly 160 samples unless a discontinuity was declared. On an event all
 * windows clear; cooldown frames cannot seed later paths. Reset preserves the
 * saturating cumulative event count. Invalid input changes neither state nor
 * event. No allocation, file I/O, lookahead, audio processing or model calls.
 * score = (full_relative-log C(n+3,6))/n
 * margin = (full_relative-log C(n+3,6))
 *          -(prefix_relative-log(1+C(n+1,2)+C(n+2,4))).
 */
int en_v7_ctc_path_mean_accept(en_v7_ctc_path_mean_state *state,
                              const float logits[4], uint64_t available_after_sample,
                              en_v7_ctc_path_mean_event *event);

#endif
