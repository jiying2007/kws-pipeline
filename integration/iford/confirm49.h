/* A past match is consumed once. Both timestamps are 40 ms PCM blocks. */
#pragma once
#include <stdint.h>
#ifdef IFORD_GATE50
#define WORD50_MIN .98f
#define SOFT50_MIN .40f
#endif

typedef struct {
    uint64_t checked, proposed;
    unsigned supported, candidate;
    float score;
} confirm49;

static inline void check49(confirm49 *s, uint64_t now, const float hard[2],
                           const float learned[2]) {
    unsigned k = learned[1] > learned[0];
    s->checked = now;
    s->supported = (!hard[0] && !hard[1] && learned[k] > learned[1-k] &&
                    learned[k] >= .50f && learned[k] <= 1.f) ? k+1 : 0;
}

static inline unsigned step49(confirm49 *s, uint64_t now, const float *path,
                              const float *word, const float limit[4],
                              unsigned *branch, float *confidence) {
    if (path) {
        unsigned k = path[1] > path[0];
        if (path[k] >= PATH49_MIN && path[k] <= 1.f) {
            s->candidate = k+1;
            s->score = path[k];
            s->proposed = now;
        }
    }
    unsigned hit = 0, source = 0;
    float score = 0;
    if (s->candidate && now-s->proposed > 6) s->candidate = 0;
    if (s->candidate && s->checked && now-s->checked <= 6) {
        if (s->candidate == s->supported) {
            hit = s->candidate;
            source = 1;
            score = s->score;
        }
        s->candidate = 0;
    }
    if (!hit && word) {
        unsigned k = word[1] > word[0];
        if (word[k] >= WORD49_MIN && word[k] <= 1.f) {
            hit = k+1;
            source = 2;
            score = word[k];
        }
#ifdef IFORD_GATE50
        else if (path && word[k] >= WORD50_MIN && word[k] < WORD49_MIN &&
                 path[k] >= SOFT50_MIN && path[k] <= 1.f) {
            hit = k+1;
            source = 3;
            score = word[k];
        }
#endif
    }
    if (!hit) return 0;
    unsigned k = hit-1;
    if (!(limit[k] <= (k ? .70f : .50f) && limit[k+2] <= (k ? .50f : .60f))) return 0;
    *confidence = score;
    *branch = source;
    return hit;
}
