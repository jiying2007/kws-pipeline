#ifndef IFORD_PCM_CTC_H
#define IFORD_PCM_CTC_H
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "frontend.h"

/* R4 fixed vocabulary. Per-stream frame numbering starts at zero. */
typedef struct {
    unsigned frame, previous, tokens, at[4], next[3];
    int confident[4];
} r5_decoder;

static inline unsigned r5_accept(r5_decoder *d, const float logits[5]) {
    unsigned best = 0, t = d->frame++;
    for (unsigned i = 1; i < 5; i++) if (logits[i] > logits[best]) best = i;
    unsigned prev = d->previous;
    d->previous = best;
    if (!best || prev == best) return 0;
    float sum = 0;
    for (unsigned i = 0; i < 5; i++) sum += expf(logits[i] - logits[best]);
    d->tokens = ((d->tokens << 4) | best) & 0xffff;
    for (unsigned i = 0; i < 3; i++) {
        d->at[i] = d->at[i+1];
        d->confident[i] = d->confident[i+1];
    }
    d->at[3] = t;
    d->confident[3] = sum <= 2.f;
    unsigned id = d->tokens == 0x1234 ? 1 : d->tokens == 0x3434 ? 2 : 0;
    if (!id || t - d->at[0] >= 150 || t < d->next[id]) return 0;
    for (unsigned i = 0; i < 4; i++) if (!d->confident[i]) return 0;
    d->next[id] = t + 50;
    return id;
}

typedef struct {
    kws_frontend_t frontend;
    float block[64];
    unsigned pending;
    r5_decoder decoder;
} r5_pcm;

static void r5_reset(r5_pcm *pcm) {
    const kws_model_t model = {.frame_length_samples=400, .frame_hop_samples=320,
        .feature_dim=32, .frontend_kind=KWS_FRONTEND_LOGMEL};
    memset(pcm, 0, sizeof *pcm);
    kws_frontend_init(&pcm->frontend, &model);
}

/* Caller consumes a full block before offering another sample. */
static int r5_push(r5_pcm *pcm, int16_t sample) {
    if (pcm->pending >= 2) return -1;
    pcm->pending += kws_frontend_push(&pcm->frontend, sample, pcm->block + 32*pcm->pending);
    return pcm->pending == 2;
}
#endif
