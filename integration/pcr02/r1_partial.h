/* SPDX-License-Identifier: Apache-2.0
 * Research-only short digital repeat check, not an acoustic echo canceller. */
#ifndef R1_PARTIAL_H
#define R1_PARTIAL_H
#include <stdint.h>
#include <string.h>

typedef struct {
    int16_t samples[1024];
    int16_t anchors[128][16];
    unsigned next, valid;
} r1_partial;

static inline void r1_partial_push(r1_partial *h, const int16_t *frame) {
    /* Only the new 10 ms of a 25 ms frame. Keep one sample per ms and
     * one complete millisecond every 8 ms for fractional delays. */
    for (unsigned i = 240; i < 400; i += 16) {
        if (!(h->next & 7u))
            memcpy(h->anchors[h->next >> 3], frame+i, sizeof h->anchors[0]);
        h->samples[h->next] = frame[i];
        h->next = (h->next + 1) & 1023u;
    }
    if (h->valid < 1024) h->valid = h->valid > 1014 ? 1024 : h->valid + 10;
}

static inline int r1_partial_match(const r1_partial *h, unsigned back, unsigned lag) {
    if (back + lag + 121 > h->valid) return 0;
    unsigned pos = h->next - back - 1;
    for (unsigned part = 0; part < 2; ++part) {
        int64_t xx = 0, yy = 0, xy = 0;
        for (unsigned i = 0; i < 60; ++i, --pos) {
            int64_t x = h->samples[pos & 1023u] - h->samples[(pos-1) & 1023u];
            int64_t y = h->samples[(pos-lag) & 1023u] - h->samples[(pos-lag-1) & 1023u];
            xx += x*x;
            yy += y*y;
            xy += x*y;
        }
        /* Both halves must be audible, same polarity and highly correlated.
         * Reject a stronger copy as evidence for this particular veto. */
        if (xx < 60*64*64 || yy < 60*64*64 || xy <= 0 ||
            xx > yy + yy/20 || (double)xy*xy < 0.995*0.995*xx*yy) return 0;
    }
    return 1;
}

/* For delay 16*m+r, recent anchor phase r pairs with an earlier sample
 * at phase zero. In reverse, anchor phase 16-r pairs with a later sample
 * m+1 ms away. Confirm both directions independently over 120 ms. */
static inline int r1_partial_fraction(const r1_partial *h, unsigned back,
                                      unsigned m, unsigned r) {
    if (back + m + 129 > h->valid) return 0;
    for (unsigned reverse = 0; reverse < 2; ++reverse) {
        unsigned t = (h->next - back - 1 - (reverse ? m+1 : 0)) & ~7u;
        int64_t xx=0, yy=0, xy=0, sx=0, sy=0;
        for (unsigned i=0; i<16; ++i, t-=8) {
            const int16_t *anchor = h->anchors[(t >> 3) & 127u];
            int x = reverse ? h->samples[(t+m+1) & 1023u] : anchor[r];
            int y = reverse ? anchor[16-r] : h->samples[(t-m) & 1023u];
            sx+=x; sy+=y; xx+=x*x; yy+=y*y; xy+=x*y;
        }
        xx=16*xx-sx*sx; yy=16*yy-sy*sy; xy=16*xy-sx*sy;
        if (xx < 256*64*64 || yy < 256*64*64 || xy <= 0 ||
            xx > yy + yy/20 || (double)xy*xy < 0.995*0.995*xx*yy) return 0;
    }
    return 1;
}

#ifdef PCR02_R1_ROLL_SIGNS
/* Advance consecutive lags from 120. Each residue modulo eight shares
 * fourteen comparisons with the window eight milliseconds earlier. */
static inline unsigned r1_roll_signs(const r1_partial *h, unsigned recent,
                                     unsigned lag, uint16_t history[8]) {
    unsigned pos = recent - lag;
    unsigned ref;
    if (lag < 128) {
        ref = 0;
        for (unsigned j=0; j<15; ++j, pos-=8)
            ref |= (unsigned)(h->samples[pos & 1023u] > h->samples[(pos-8) & 1023u]) << j;
    } else {
        ref = history[lag & 7u] >> 1;
        ref |= (unsigned)(h->samples[(pos-112) & 1023u] > h->samples[(pos-120) & 1023u]) << 14;
    }
    history[lag & 7u] = (uint16_t)ref;
    return ref;
}
#endif

static inline int r1_partial_repeat(const r1_partial *h) {
    if (h->valid < 160 + 120 + 121) return 0;
    for (unsigned back = 160; back <= 280; back += 40) {
        /* Positive gain preserves the direction of adjacent changes. Check
         * 15 signs before the two full correlations. Allow two sign errors.
         * Keep the integral path for short histories before anchors fill. */
        if (h->valid < back + 120 + 121) break;
        unsigned recent = (h->next - back - 1) & ~7u;
        uint16_t signs[16] = {0};
        for (unsigned j=0; j<15; ++j) {
            const int16_t *a = h->anchors[((recent >> 3)-j) & 127u];
            const int16_t *b = h->anchors[((recent >> 3)-j-1) & 127u];
            for (unsigned r=0; r<16; ++r)
                signs[r] |= (uint16_t)((a[r] > b[r]) << j);
        }
#ifdef PCR02_R1_ROLL_SIGNS
        uint16_t history[8] = {0};
#endif
        for (unsigned lag=120; lag<=350 && back+lag+121<=h->valid; ++lag) {
            if (back+lag+129 > h->valid) {
                if (r1_partial_match(h,back,lag)) return 1;
                continue;
            }
#ifdef PCR02_R1_ROLL_SIGNS
            unsigned ref = r1_roll_signs(h, recent, lag, history);
#else
            unsigned earlier = recent - lag;
            unsigned ref = 0;
            for (unsigned j=0; j<15; ++j, earlier-=8)
                ref |= (unsigned)(h->samples[earlier & 1023u] >
                                  h->samples[(earlier-8) & 1023u]) << j;
#endif
            for (unsigned r=0; r<(lag==350 ? 1u : 16u); ++r) {
                unsigned mask = signs[r] ^ ref;
                mask &= mask-1;
                if (mask & (mask-1)) continue;
                if (r ? r1_partial_fraction(h,back,lag,r) :
                        r1_partial_match(h,back,lag)) return 1;
            }
        }
    }
    return 0;
}
#endif
