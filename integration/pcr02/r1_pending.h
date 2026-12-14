/* SPDX-License-Identifier: Apache-2.0
 * Included after r1_repair.h. At most one exact K1 is pending. */
#ifndef PCR02_R1_PENDING_H
#define PCR02_R1_PENDING_H
#include "fsmn_sdk.h"
#ifndef R1_PENDING_PHASE
#define R1_PENDING_PHASE 0
#endif
#ifndef R1_PENDING_STRICT
#define R1_PENDING_STRICT 0
#endif
#ifndef R1_PENDING_COOLDOWN
#define R1_PENDING_COOLDOWN 0
#endif

#define R1_PENDING_LAST_AGE 14u
#define R1_PENDING_SLACK(first) (R1_PENDING_PHASE && (first) <= 3)

typedef struct {
    fsmn_event held;
    uint64_t old_k1, first_xiao, second_xiao;
    unsigned close_wo;
} r1_pending;

static inline int r1_pending_flush(r1_pending *p, uint64_t delivery, fsmn_event *out) {
    if (!p->held.keyword_id) return 0;
    *out = p->held;
    out->delivery_end_sample = delivery;
    p->held.keyword_id = 0;
    return 1;
}

/* Snapshot only before a new WO. r1_propose consumes the four peaks on hit. */
static inline int r1_wide_prefix(const r1_history *h, uint64_t frame) {
    if (h->used < 3) return 0;
    const r1_peak *p = h->peaks + h->used - 3;
    uint64_t a = p[1].frame-p[0].frame, b = p[2].frame-p[1].frame;
    /* Preserve the 18-frame prefix span at the short boundary. Avoid
     * holding a one-frame XIAO-WO transition for another pair. */
    if (R1_PENDING_PHASE && frame-p[2].frame < 2) return 0;
    return p[0].best == 1027 && p[1].best == 1401 && p[2].best == 1462 &&
           (b >= 7 || (R1_PENDING_PHASE && !R1_PENDING_STRICT && b == 6 && a >= 12)) &&
           frame-p[2].frame <= 6 && (a >= 11 || b >= 11);
}

struct r1d_stream;
static inline int r1_pending_step(r1_pending *p, r1_history *h, fsmn_detector *d,
        uint64_t frame, unsigned best, const double *scores, int packed,
        int (*partial)(const struct r1d_stream *), const struct r1d_stream *core,
        fsmn_event *out) {
    int peak = best && best != d->previous;
    int wide = peak && best == 2093 && r1_wide_prefix(h, frame);
    uint64_t start = wide ? h->peaks[h->used-3].frame : 0;
    uint64_t xiao = wide ? h->peaks[h->used-1].frame : 0;
    uint64_t old_k1 = d->next_allowed[0], old_k2 = d->next_allowed[1];
    int word = r1_repair_step(h, d, frame, best, scores, packed);
    if (word < 0) return word;
    if (p->held.keyword_id) {
        /* No complete new four-peak word can arise in two new peaks
         * following a DISJOINT hit. Fail closed on a contract change. */
        if (word) return -1;
        uint64_t age = frame - p->held.model_frame;
        uint64_t first = p->held.model_frame - p->first_xiao;
        /* One frame of slack only for a compact first pair. */
        unsigned slack = R1_PENDING_SLACK(first);
        if (!p->second_xiao && peak && best == 1462 && age <= 9 + slack) {
            p->second_xiao = frame;
            return 0;
        }
        if (!peak && age < (p->second_xiao ? R1_PENDING_LAST_AGE : 9u) + slack) return 0;
        if (p->second_xiao && peak && best == 2093 && age <= R1_PENDING_LAST_AGE + slack &&
            frame >= old_k2 && !(partial && partial(core))) {
            uint64_t last = frame - p->second_xiao;
            uint64_t diff = first > last ? first-last : last-first;
            if (r1_k2_pairs_fit(first, last) && !(p->close_wo && diff > 6)) {
                d->next_allowed[0] = p->old_k1;
                d->next_allowed[1] = frame + FSMN_REFRACTORY_FRAMES;
                d->used = h->used = 0;
                d->token_frames[0] = p->first_xiao;
                p->held.keyword_id = 0;
                out->keyword_id = 2;
                out->first_token_frame = p->first_xiao;
                return 2;
            }
        }
        return r1_pending_flush(p, out->delivery_end_sample, out);
    }
    if (!word) return 0;
    if (word == 2 && partial && partial(core)) {
        d->next_allowed[1] = old_k2;
        return 0;
    }
    out->keyword_id = (unsigned)word;
    out->first_token_frame = d->token_frames[0];
    if (word == 1 && wide && start == out->first_token_frame) {
#if R1_PENDING_COOLDOWN
        /* Equality is still a legal K2. Keep the detector's K1 cooldown
         * and consumed history exactly as for an ordinary immediate K1. */
        unsigned slack = R1_PENDING_SLACK(frame - xiao);
        if (old_k2 > frame && old_k2 - frame > R1_PENDING_LAST_AGE + slack)
            return 1;
#endif
        p->held = *out;
        p->first_xiao = xiao;
        p->second_xiao = 0;
        p->old_k1 = old_k1;
        p->close_wo = r1_close_wo(scores, packed);
        return 0;
    }
    return word;
}
#endif
