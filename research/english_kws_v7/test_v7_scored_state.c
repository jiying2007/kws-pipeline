#include "v7_ctc_scored.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "scored state check failed at line %d\n", __LINE__); return 1; \
} } while (0)

static en_v7_ctc_scored_state state, before;

int main(void)
{
    en_v7_ctc_scored_parameters parameters = {3u, 64u, 1600u, 0.5, 0.0};
    en_v7_ctc_scored_event event, previous;
    const float target[3][4] = {{0.0f, 12.0f, -12.0f, -12.0f},
                                {0.0f, -12.0f, 12.0f, -12.0f},
                                {0.0f, -12.0f, -12.0f, 12.0f}};
    float invalid[4] = {0.0f, NAN, 0.0f, 0.0f};
    uint64_t clock;
    uint32_t random = UINT32_C(874831);
    unsigned i, j;
    CHECK(en_v7_ctc_scored_state_bytes() == sizeof(state));
    CHECK(en_v7_ctc_scored_init(&state, 1u, &parameters) == EN_V7_CTC_OK);
    for (i = 0u; i < 3u; ++i) {
        CHECK(en_v7_ctc_scored_accept(&state, target[i], 512u + 160u * i, &event) == EN_V7_CTC_OK);
        CHECK(event.detected == (i == 2u));
    }
    CHECK(event.keyword_id == 1u && event.window_frames == 3u &&
          event.window_first_frame_sample == 512u && isfinite(event.score));
    memcpy(&before, &state, sizeof(state));
    memcpy(&previous, &event, sizeof(event));
    CHECK(en_v7_ctc_scored_accept(&state, invalid, 992u, &event) == EN_V7_CTC_NONFINITE);
    CHECK(memcmp(&before, &state, sizeof(state)) == 0 && memcmp(&previous, &event, sizeof(event)) == 0);
    CHECK(en_v7_ctc_scored_reset(&state) == EN_V7_CTC_OK && state.event_count == 1u);
    CHECK(en_v7_ctc_scored_accept(&state, target[0], 512u, &event) == EN_V7_CTC_OK);
    CHECK(en_v7_ctc_scored_accept(&state, target[1], 672u, &event) == EN_V7_CTC_OK);
    CHECK(en_v7_ctc_scored_discontinuity(&state, 4000u) == EN_V7_CTC_OK);
    CHECK(en_v7_ctc_scored_accept(&state, target[2], 4160u, &event) == EN_V7_CTC_OK && !event.detected);
    CHECK(en_v7_ctc_scored_reset(&state) == EN_V7_CTC_OK);
    /* Small deterministic invariant sweep runs under CTest sanitizers and
     * cross compilers as well as in a Release build with NDEBUG. */
    clock = 512u;
    for (i = 0u; i < 1024u; ++i) {
        float logits[4];
        for (j = 0u; j < 4u; ++j) {
            random ^= random << 13u; random ^= random >> 17u; random ^= random << 5u;
            logits[j] = ((float)(random % 20001u) - 10000.0f) / 1000.0f;
        }
        CHECK(en_v7_ctc_scored_accept(&state, logits, clock, &event) == EN_V7_CTC_OK);
        CHECK(!event.score_available || (isfinite(event.score) && isfinite(event.complete_margin) &&
              event.window_frames >= parameters.min_window_frames &&
              event.window_frames <= parameters.max_window_frames && event.window_first_frame_sample <= clock));
        CHECK(!event.detected || (event.score_available && event.keyword_id == 1u &&
              event.score >= parameters.score_threshold && event.complete_margin >= parameters.min_complete_margin));
        clock += 160u;
    }
    return 0;
}
