#pragma once
#include <stdint.h>

/* Host research, one instance per stream. Call in frame order. Zero is no
 * event. Slot 0 is the reference. A vote cannot be reused for a second hit. */
typedef struct {
    uint64_t last[3], pending[2][3];
} observer_vote;

static inline unsigned vote_accept(observer_vote *v, uint64_t frame,
                                   unsigned path, unsigned word) {
    if (!word || word > 2 || path > 2) return 0;
    uint64_t tick = frame + 1;
    if (path) {
        uint64_t other = v->pending[2-path][word];
        v->pending[path-1][word] = tick;
        if (!other || tick-other > 5) return 0;
        for (unsigned k = 1; k <= 2; k++)
            v->pending[0][k] = v->pending[1][k] = 0;
    }
    if (v->last[3-word] == tick || (v->last[word] && tick-v->last[word] < 50)) return 0;
    v->last[word] = tick;
    return word;
}
