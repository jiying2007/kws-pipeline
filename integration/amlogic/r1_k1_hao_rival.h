#ifndef R1_K1_HAO_RIVAL_H
#define R1_K1_HAO_RIVAL_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { R1_K1_HAO_RING = 64, R1_K1_HAO_STATES = 4 };

typedef struct {
    unsigned best;
    float margin[R1_K1_HAO_STATES];
    float hao_rival, hao, blank;
} r1_k1_hao_frame;

static inline void r1_k1_hao_record(r1_k1_hao_frame *frame, const float *logits, unsigned count, unsigned best)
{
    static const unsigned tokens[R1_K1_HAO_STATES] = {1027, 1401, 1462, 2093};
    unsigned top = logits[1] >= logits[2] ? 1 : 2;
    unsigned second = top == 1 ? 2 : 1;
    for (unsigned i = 3; i < count; ++i) {
        if (logits[i] > logits[top]) {
            second = top;
            top = i;
        } else if (logits[i] > logits[second]) {
            second = i;
        }
    }
    frame->best = best;
    frame->hao = logits[tokens[1]];
    frame->blank = logits[0];
    frame->hao_rival = logits[top == tokens[1] ? second : top];
    for (unsigned i = 0; i < R1_K1_HAO_STATES; ++i) {
        const float rival = logits[top == tokens[i] ? second : top];
        frame->margin[i] = fminf(6.f, fmaxf(-15.f, logits[tokens[i]] - fmaxf(rival, frame->blank - 3.f)));
    }
}

static inline int r1_k1_hao_veto(const r1_k1_hao_frame *ring, uint64_t first, uint64_t latest)
{
    if (first)
        --first;
    if (first >= latest || latest - first > 60)
        return 0;
    const unsigned n = (unsigned)(latest - first + 1);
    float score[R1_K1_HAO_RING], next[R1_K1_HAO_RING];
    unsigned hao[R1_K1_HAO_RING] = {0}, next_hao[R1_K1_HAO_RING];
    for (unsigned i = 0; i < n; ++i)
        score[i] = i < 6 ? ring[(first + i) % R1_K1_HAO_RING].margin[0] : -INFINITY;
    for (unsigned state = 1; state < R1_K1_HAO_STATES; ++state) {
        for (unsigned i = 0; i < n; ++i) {
            float best = -INFINITY;
            unsigned parent = 0;
            for (unsigned gap = 3; gap <= 14 && gap <= i; ++gap) {
                const float value = score[i-gap] - (float)(.12 * abs((int)gap - 7));
                if (value > best) {
                    best = value;
                    parent = i - gap;
                }
            }
            next[i] = best + ring[(first + i) % R1_K1_HAO_RING].margin[state];
            next_hao[i] = state == 1 ? i : hao[parent];
        }
        memcpy(score, next, n * sizeof(*score));
        memcpy(hao, next_hao, n * sizeof(*hao));
    }
    unsigned best = n > 5 ? n - 5 : 0;
    for (unsigned i = best + 1; i < n; ++i)
        if (score[i] > score[best])
            best = i;
    if (!isfinite(score[best]))
        return 0;
    const unsigned center = hao[best];
    for (unsigned i = center ? center - 1 : 0; i <= center + 1 && i < n; ++i) {
        const r1_k1_hao_frame *frame = &ring[(first + i) % R1_K1_HAO_RING];
        if (frame->best != 0 && frame->best != 1401 && frame->hao_rival > frame->hao &&
            frame->hao_rival - frame->blank >= 6.f)
            return 1;
    }
    return 0;
}

#endif
