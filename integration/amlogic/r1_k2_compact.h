#ifndef R1_K2_COMPACT_H
#define R1_K2_COMPACT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct r1_k2_compact r1_k2_compact;
struct r1_sherpa_review;

typedef struct {
    uint64_t start, end, ready;
} r1_k2_compact_offer;

/* One scorer per continuous review stream. All samples are segment-relative.
 * Observation consumes consecutive batches of four encoder frames. */
r1_k2_compact *r1_k2_compact_create(void);
void r1_k2_compact_destroy(r1_k2_compact *state);
int r1_k2_compact_observe(r1_k2_compact *state, uint64_t ready, uint64_t packet_end,
                          int64_t first, const float *frames, int32_t count, int32_t dimension);
int r1_k2_compact_take(r1_k2_compact *state, uint64_t available, int packet_complete,
                       r1_k2_compact_offer *offer);

int r1_sherpa_review_enable_compact(struct r1_sherpa_review *review);
void r1_sherpa_review_compact_packet(struct r1_sherpa_review *review, uint64_t packet_end);
int r1_sherpa_review_take_compact(struct r1_sherpa_review *review, uint64_t available,
                                  int packet_complete, r1_k2_compact_offer *offer);
#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
int r1_k2_compact_take_greeting(r1_k2_compact *state, uint64_t available, r1_k2_compact_offer *offer);
int r1_sherpa_review_take_greeting(struct r1_sherpa_review *review, uint64_t available,
                                   r1_k2_compact_offer *offer);
#endif

#ifdef __cplusplus
}
#endif
#endif
