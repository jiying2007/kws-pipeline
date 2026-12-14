/* Host-only bridge to the existing IFORD PCM frontend and CTC decoder. */
#include "pcm_ctc.h"
#include <stddef.h>

int r4_features(const int16_t *samples, size_t n, float *dst, size_t frames) {
    if (!samples || !dst || n < 400 || frames != 1 + (n-400)/320) return -1;
    r5_pcm pcm;
    r5_reset(&pcm);
    size_t used = 0;
    for (size_t i = 0; i < n; ++i) {
        if (r5_push(&pcm, samples[i]) < 0) return -1;
        if (pcm.pending == 2 || (i+1 == n && pcm.pending)) {
            if (used + pcm.pending > frames) return -1;
            memcpy(dst + 32*used, pcm.block, pcm.pending*32*sizeof(float));
            used += pcm.pending;
            pcm.pending = 0;
        }
    }
    return used == frames ? 0 : -1;
}

int r4_decode_bounds(const float *scores, size_t frames, uint8_t *ids, uint32_t *starts) {
    if (!scores || !ids || frames > UINT32_MAX - 50) return -1;
    r5_decoder decoder = {0};
    for (size_t i = 0; i < frames; ++i) {
        for (size_t j = 0; j < 5; ++j)
            if (!isfinite(scores[i*5+j])) return -1;
        ids[i] = (uint8_t)r5_accept(&decoder, scores+i*5);
        if (starts) starts[i] = ids[i] ? decoder.at[0] : 0;
    }
    return 0;
}

int r4_decode(const float *scores, size_t frames, uint8_t *ids) {
    return r4_decode_bounds(scores, frames, ids, NULL);
}
