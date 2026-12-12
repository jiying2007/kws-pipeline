#include "pair.h"
#include "front.h"
#include <math.h>
#include <string.h>

void pair_init(pair_state *s)
{
    memset(s, 0, sizeof *s);
    s->filled = PAIR_FRAME - PAIR_HOP;
}

static unsigned decide(const float scores[24])
{
    unsigned mask = 0;
    for (unsigned arm = 0; arm < 2; ++arm) {
        const float *r = scores + arm*PAIR_CLASSES;
        if (!isfinite(r[arm]) || r[arm] < .27)
            continue;
        unsigned j;
        for (j = 0; j < PAIR_CLASSES; ++j)
            if (!isfinite(r[j]) || (j != arm && (double)r[arm] - r[j] < .04))
                break;
        if (j == PAIR_CLASSES)
            mask |= 1u << arm;
    }
    return mask;
}

static void close_segment(pair_state *s, const float *w, pair_emit emit, void *user)
{
    if (s->active_end > PAIR_MAX)
        return;
    unsigned max_peak = 0;
    for (unsigned i = 0; i < s->active_end; ++i)
        if (s->peak[i] > max_peak)
            max_peak = s->peak[i];
    const double threshold = max_peak*.035 > 96.0 ? max_peak*.035 : 96.0;
    unsigned l = 0, h = s->active_end;
    while (l < h && s->peak[l] < threshold)
        ++l;
    while (l < h && s->peak[h-1] < threshold)
        --h;
    if (h - l < 18)
        return;
    float scores[PAIR_SCORES];
    pair_score(s->power + l*PAIR_BANDS, (int)(h-l), w, scores);
    if (emit)
        emit(user, s->samples, scores, decide(scores));
}

static void next_frame(pair_state *s, const float *w, pair_emit emit, void *user)
{
    unsigned peak = 0;
    for (unsigned i = PAIR_FRAME - PAIR_HOP; i < PAIR_FRAME; ++i) {
        const int32_t v = s->pcm[i];
        const unsigned p = (unsigned)(v < 0 ? -v : v);
        if (p > peak)
            peak = p;
    }
    if (peak < 96 && !s->span)
        return;
    /* Retain internal gaps, omit trailing silence when scoring. Saturate
     * span on long utterances and wait for the endpoint before restarting. */
    if (s->span < PAIR_MAX) {
        s->peak[s->span] = (uint16_t)peak;
        kw_frame(s->pcm, s->power + s->span*PAIR_BANDS);
    }
    if (s->span <= PAIR_MAX)
        ++s->span;
    if (peak >= 96) {
        s->active_end = s->span;
        s->gap = 0;
    } else if (++s->gap == 12) {
        close_segment(s, w, emit, user);
        s->span = s->active_end = s->gap = 0;
    }
}

void pair_feed(pair_state *s, const int16_t *pcm, size_t n,
               const float *w, pair_emit emit, void *user)
{
    while (n) {
        const size_t room = PAIR_FRAME - s->filled;
        const size_t take = room < n ? room : n;
        memcpy(s->pcm + s->filled, pcm, take * sizeof *pcm);
        s->filled += (unsigned)take;
        s->samples += take;
        pcm += take;
        n -= take;
        if (s->filled == PAIR_FRAME) {
            next_frame(s, w, emit, user);
            s->filled = PAIR_FRAME - PAIR_HOP;
            memmove(s->pcm, s->pcm + PAIR_HOP, s->filled * sizeof *s->pcm);
        }
    }
}

void pair_drain(pair_state *s, const float *w, pair_emit emit, void *user)
{
    static const int16_t zeros[PAIR_HOP] = {0};
    for (unsigned j = 0; j < 14; ++j)
        pair_feed(s, zeros, PAIR_HOP, w, emit, user);
    pair_init(s);
}
