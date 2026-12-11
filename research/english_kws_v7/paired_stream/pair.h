#ifndef KW_PAIR_H
#define KW_PAIR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    PAIR_HOP = 160, PAIR_BANDS = 40, PAIR_FRAME = 400, PAIR_MAX = 150,
    PAIR_CLASSES = 12, PAIR_SCORES = 24, PAIR_FILTERS = 96, PAIR_DIM = 1536,
    PAIR_SHARED = PAIR_FILTERS*100 + PAIR_DIM, PAIR_STRIDE = PAIR_DIM+1,
    PAIR_WEIGHT_FLOATS = PAIR_SHARED + PAIR_SCORES * PAIR_STRIDE
};

/* Allocate a separate state for each audio stream, preferably outside the
 * audio callback stack. No heap allocation. Fields are private to pair.c. */
typedef struct {
    uint64_t samples;
    unsigned filled, span, active_end, gap;
    int16_t pcm[PAIR_FRAME];
    uint16_t peak[PAIR_MAX];
    float power[PAIR_MAX * PAIR_BANDS];
} pair_state;

/* The sample count at decision includes endpoint and drain padding.
 * scores is borrowed for this callback only. The mask has bit 0 for model 0
 * and bit 1 for model 1. A rejection also emits, with mask 0. */
typedef void (*pair_emit)(void *user, uint64_t end_sample,
                          const float scores[24], unsigned mask);

/* z is the trimmed n_frames x 40 matrix of linear powers, 1..150 frames.
 * w contains 96 x 100 patch filters, 1536 pooled means, then model 0
 * and model 1, each with 12 rows of 1536 coefficients plus one bias. */
void pair_score(const float *z, int n_frames, const float *w, float scores[24]);

void pair_init(pair_state *s);
/* n counts mono PCM16 samples at 16 kHz. Input chunks may have any size.
 * Keep weights constant for a stream. The callback must not reenter s. */
void pair_feed(pair_state *s, const int16_t *pcm, size_t n,
               const float *w, pair_emit emit, void *user);
/* End of stream only. Append 14 hops of zeros, then reset the state. */
void pair_drain(pair_state *s, const float *w, pair_emit emit, void *user);

#ifdef __cplusplus
}
#endif
#endif
