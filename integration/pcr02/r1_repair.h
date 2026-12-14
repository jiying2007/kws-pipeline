/* SPDX-License-Identifier: Apache-2.0
 * Research-only recovery after greedy CTC. No extra event on a blank, no
 * concatenation through a reset, no use of a suppressed prefix after a hit. */
#ifndef PCR02_R1_REPAIR_H
#define PCR02_R1_REPAIR_H
#include "fsmn_detector.h"
#include "r1_scores.h"
#include "r1_k2_pair.h"
#include <string.h>

typedef struct {
    uint64_t frame;
    uint32_t best;
    uint32_t alternative;
#if R1_K2_TRIPLE_X
    unsigned soft_xiao;
#endif
#if R1_WEAK_REPEAT
    unsigned weak_repeat;
#if R1_K2_CONTEXT
    unsigned uncertain_run;
#endif
#endif
#if R1_K1_OVERLAP
    unsigned weak_onset;
#endif
#if R1_K2_AMBIGUOUS
    unsigned close_wo;
#if R1_K2_WU
    unsigned near_wu;
#endif
#if R1_K2_BLANK
    /* Tagged by best: WO retains one XIAO offset, XIAO a WO bit set.
     * Every newly appended peak starts with both interpretations zero. */
    unsigned blank_evidence;
#if R1_K2_LONG_PAIR
    unsigned clear_xiao;
#endif
#if R1_K2_MARGIN
    double xiao_deficit;
#endif
#endif
#if R1_K2_INNER
    unsigned inner_wo;
#endif
#if R1_K2_XIAO
    unsigned xiao_with_wo;
#endif
#if R1_K2_ECHO
    unsigned near_wo;
#if R1_K2_WEAK_X
    /* WO: a strong competing onset. Outside winner: a weak transition. */
    unsigned near_xiao;
#endif
#endif
#if R1_K2_ISOLATED
    /* XIAO: previous frame lacks WO support. WO: both neighbors checked
     * by the time a subsequent XIAO and terminal WO can arrive. */
    unsigned isolated;
#endif
#endif
} r1_peak;

#if R1_K2_LEADING_WO
/* The detector already matched XIAO WO XIAO WO. Look one peak further
 * back, within this unconsumed history, before accepting the final WO. */
static int r1_leading_wo(const r1_peak *p, uint64_t frame) {
    if ((p[0].best != 1600 && p[0].best != 2093) || p[1].frame - p[0].frame > 8)
        return 0;
    uint64_t first = p[2].frame - p[1].frame, last = frame - p[3].frame;
#if R1_K2_LEADING_FIRST_ONLY
    return first >= 11 && first >= last + 3;
#else
    return (first >= 11 && first >= last + 3) || p[3].frame - p[2].frame >= 21;
#endif
}
#endif

#if R1_K2_ISOLATED
static int r1_unsupported_wo(const double *scores, int packed) {
    double wo = r1_score(scores, 2093, packed);
    if (scores[0] - wo <= 4.0) return 0;
    if (packed) return scores[R1_OTHER] > wo;
    for (unsigned i = 1; i < FSMN_VOCABULARY_SIZE; ++i)
        if (i != 1027 && i != 1401 && i != 1462 && i != 2093 && scores[i] > wo) return 1;
    return 0;
}

static int r1_isolated_pair(const r1_peak *p, uint64_t frame) {
    return p[0].best == 1462 && p[1].best == 2093 && p[2].best == 1462 &&
           p[1].isolated && p[1].frame - p[0].frame <= 4 &&
           p[2].frame - p[1].frame <= 5 && frame - p[2].frame <= 5;
}
#endif

#if R1_K2_AMBIGUOUS
static int r1_uncertain_pair(const r1_peak *p, uint64_t last) {
#if R1_K2_WU
    if (p[0].best == 1462 && p[0].weak_onset && p[1].near_wu) return 1;
#endif
    uint64_t first = p[1].frame - p[0].frame;
    return p[1].close_wo && (first > last ? first - last : last - first) > 6;
}

static unsigned r1_wo_within(const double *scores, int packed, double margin) {
    if (packed) return scores[4] - scores[R1_OTHER] <= margin;
    for (unsigned i = 1; i < FSMN_VOCABULARY_SIZE; ++i) {
        if (i == 1027 || i == 1401 || i == 1462 || i == 2093) continue;
        if (scores[2093] - scores[i] <= margin) return 1;
    }
    return 0;
}

static unsigned r1_close_wo(const double *scores, int packed) {
    return r1_wo_within(scores, packed, 4.0);
}
#endif

typedef struct {
    r1_peak peaks[5];
    unsigned used;
#if R1_WEAK_TRANSITION
    unsigned weak_xiao;
#endif
} r1_history;

#if R1_K1_ORIGINAL
/* Evaluate before the next frame. Only exact NI HAO and its XIAO
 * continuation may select the original suffix classifier. */
static int r1_original_suffix(const r1_history *h, uint64_t frame) {
    unsigned n = h->used;
#if R1_K2_TERMINAL
    /* Select the fitted WO row only after an intact XIAO WO XIAO.
     * A competing peak, a consumed history or a reset ends eligibility. */
    if (n >= 3) {
        const r1_peak *q = h->peaks + n - 3;
        if (q[0].best == 1462 && q[1].best == 2093 && q[2].best == 1462 &&
            frame - q[0].frame <= 40 && frame - q[2].frame >= 3 &&
            frame - q[2].frame <= 10) return 2;
    }
#endif
    if (n && h->peaks[n-1].best == 1462) --n;
    if (n < 2) return 0;
    const r1_peak *p = h->peaks + n - 2;
    if (p[0].best != 1027 || p[1].best != 1401 || frame - p[0].frame > 40) return 0;
    uint64_t xiao = n == h->used ? frame : p[2].frame;
    return xiao - p[1].frame <= R1_K1_LIMIT;
}
#endif

static void r1_history_reset(r1_history *h, fsmn_detector *d) {
    h->used = 0;
#if R1_WEAK_TRANSITION
    h->weak_xiao = 0;
#endif
    fsmn_detector_init(d);
}

static uint32_t r1_alternative(const double *scores, uint32_t best, int packed) {
#if R1_COMPETITOR
    /* Only these four scores and blank are guaranteed to be dense in the
     * screened head. This is a local logit margin, not a posterior. */
    static const uint32_t ids[4] = {1027, 1401, 1462, 2093};
    uint32_t alt = 0;
    for (unsigned j = 0; j < 4; ++j)
        if (ids[j] != best && r1_score(scores,ids[j],packed) > r1_score(scores,alt,packed)) alt = ids[j];
    if (alt && r1_score(scores,best,packed) - r1_score(scores,alt,packed) <= 4.0) return alt;
#else
    (void)scores;
    (void)packed;
    (void)best;
#endif
    return 0;
}

#if R1_K2_MARGIN || R1_K2_XIAO
static int r1_terminal_margin(const double *scores, int packed, double deficit) {
    /* Compare WO with the strongest non-command class. */
    unsigned other = packed ? (unsigned)scores[R1_OTHER_ID] : 1;
    for (unsigned i = 2; !packed && i < FSMN_VOCABULARY_SIZE; ++i) {
        if (i == 1027 || i == 1401 || i == 1462 || i == 2093) continue;
        if (scores[i] > scores[other]) other = i;
    }
    if (other == 1164 || other == 1229 || other == 1479 || other == 1600) return 0;
    double lead = r1_score(scores,2093,packed) - r1_score(scores,other,packed);
    return lead > 2.0 && lead > deficit;
}
#endif

static int r1_propose(r1_history *h, fsmn_detector *d, uint64_t frame,
                          uint32_t best, const double *scores, int packed) {
    const int new_peak = best && best != d->previous;
#if R1_K2_CONTEXT
    /* Keep the incoming XIAO as a fresh onset in both histories. Do not
     * reset the stream clock, CTC collapse or either refractory limit. */
    if (new_peak && best == 1462 && h->used && frame == d->next_frame) {
        const r1_peak *last = h->peaks + h->used - 1;
        /* A short duplicate can trail a confident first WO in slow speech. */
        int duplicate = h->used >= 3 && last[-2].best == 1462 && last[-1].best == 2093 &&
                        !last[-1].uncertain_run && last->frame - last[-1].frame <= 6;
        if (last->best == 2093 && last->uncertain_run && !duplicate &&
            frame - last->frame > 12)
            d->used = h->used = 0;
    }
#endif
#if R1_K2_AMBIGUOUS
    const uint64_t previous_limit = d->next_allowed[1];
#endif
    int word = fsmn_detector_step(d, frame, best);
    if (word < 0) return word;
#if R1_K2_AMBIGUOUS
    if (word == 2 && h->used >= 3 &&
        (r1_uncertain_pair(h->peaks + h->used - 3, frame - h->peaks[h->used - 1].frame)
#if R1_K2_LEADING_WO
         || (h->used >= 4 && r1_leading_wo(h->peaks + h->used - 4, frame))
#endif
#if R1_K2_ISOLATED
         || r1_isolated_pair(h->peaks + h->used - 3, frame)
#endif
        )) {
        d->next_allowed[1] = previous_limit;
#if R1_K2_CONSUME
        /* Preserve the frame clock, token collapse and existing cooldown. */
        d->used = h->used = 0;
        return 0;
#else
        /* DISJOINT clears only the count. Keep the suffix for the next pair. */
        d->used = 4;
        word = 0;
#endif
    }
#endif
    if (word || d->blank_run >= FSMN_BLANK_RESET_FRAMES) h->used = 0;
#if R1_K2_ISOLATED
    if (h->used) {
        r1_peak *prev = h->peaks + h->used - 1;
        uint64_t age = frame - prev->frame;
        if (prev->best == 1462 && age <= 3 && best != 2093)
            prev->isolated = !best && r1_unsupported_wo(scores, packed);
        if (prev->best == 2093 && prev->isolated && age == 1)
            prev->isolated = !best && r1_unsupported_wo(scores, packed);
    }
#endif
#if R1_K2_FIRST_BLANK
    /* Evidence belongs to the preceding XIAO only. Keep all plausible
     * positions until the length of the second pair is known. */
    if (!best && h->used && h->peaks[h->used-1].best == 1462) {
        r1_peak *x = h->peaks + h->used - 1;
        uint64_t gap = frame - x->frame;
#if R1_K2_EARLY_WO
        int eligible = gap >= 5 && gap <= 10 && scores[0] - r1_score(scores,2093,packed) <= 4.0;
        if (gap == 4 && scores[0] - r1_score(scores,2093,packed) <= 3.0) eligible = 1;
        if (eligible) {
#else
        if (gap >= 5 && gap <= 10 && scores[0] - r1_score(scores,2093,packed) <= 4.0) {
#endif
            double wo = r1_score(scores,2093,packed);
            unsigned other = packed ? (unsigned)scores[R1_OTHER_ID] : 1;
            for (unsigned i = 2; !packed && i < FSMN_VOCABULARY_SIZE; ++i)
                if (i != 1027 && i != 1401 && i != 1462 && i != 2093 &&
                    scores[i] > scores[other]) other = i;
            double rival = packed ? scores[R1_OTHER] : scores[other];
            if (rival - wo <= 2.0 && r1_score(scores,1462,packed) - wo <= 2.0 &&
                r1_score(scores,1027,packed) < wo && r1_score(scores,1401,packed) < wo) {
#if R1_K2_EARLY_WO
                if (gap == 4) {
                    /* Bit 12 is independent of the two six-position masks. */
                    if (rival - wo <= 1.5 && r1_score(scores,1462,packed) - wo <= 1.5)
                        x->blank_evidence |= 1u << 12;
                } else
#endif
                {
                    /* Bits 0..5: normal, 6..11: require a stronger final WO. */
                    unsigned bit = (unsigned)gap - 5;
#if R1_K2_FIRST_WU
                    if (rival > wo && (other == 1164 || other == 1229 || other == 1479))
                        bit += 6;
#endif
                    x->blank_evidence |= 1u << bit;
                }
            }
        }
    }
#endif
#if R1_K2_BLANK
    /* Only retain evidence on the current WO. A blank cannot emit a word. */
    if (!best && h->used >= 2) {
        r1_peak *p = h->peaks + h->used - 2;
        uint64_t gap = frame - p[1].frame;
        if (p[0].best == 1462 && p[1].best == 2093 && !p[1].close_wo &&
            gap >= 6 && gap <= 16 && scores[0] - r1_score(scores,1462,packed) <= 4.0) {
            double xiao = r1_score(scores,1462,packed);
            double rival = packed ? scores[R1_OTHER] : -DBL_MAX;
            for (unsigned i = 1; !packed && i < FSMN_VOCABULARY_SIZE; ++i)
                if (i != 1462 && scores[i] > rival) rival = scores[i];
            if (rival - xiao <= 2.0 && r1_score(scores,2093,packed) - xiao <= 2.0 &&
                r1_score(scores,1027,packed) < xiao && r1_score(scores,1401,packed) < xiao) {
                p[1].blank_evidence = (unsigned)gap;
#if R1_K2_LONG_PAIR
                /* Replace with the evidence for this exact offset, never
                 * combine a prior strong runner-up with a later weak one. */
                p[1].clear_xiao = scores[0] - xiao <= 2.5 && xiao - rival >= 2.0 &&
                    xiao - r1_score(scores,2093,packed) >= 2.0 &&
                    xiao - r1_score(scores,1027,packed) >= 2.0 &&
                    xiao - r1_score(scores,1401,packed) >= 2.0;
#endif
#if R1_K2_MARGIN
                p[1].xiao_deficit = scores[0] - xiao;
#endif
            }
        }
    }
#endif
#if R1_K2_CONTEXT
    /* A weak first frame often develops into a confident WO. */
    if (!new_peak && best == 2093 && h->used &&
        r1_score(scores,2093,packed) - scores[0] > 1.0 &&
        !r1_wo_within(scores, packed, 1.0))
        h->peaks[h->used-1].uncertain_run = 0;
#endif
    if (word || !new_peak) return word;

#if R1_WEAK_REPEAT
    /* Keep the first and last WO when a weak peak splits a short
     * duplicate. Only the repair history changes, never the raw CTC. */
    int collapsed = 0;
    if (best == 2093 && h->used >= 3) {
        const r1_peak *p = h->peaks + h->used - 3;
        if (p[0].best == 1462 && p[1].best == 2093 && p[2].best == 2093 &&
            p[2].weak_repeat && frame - p[1].frame <= 5) {
            --h->used;
            collapsed = 1;
        }
    }
#endif
#if R1_K2_TRIPLE_X
    /* Keep both outer XIAO peaks of a short split onset. The existing
     * split-pair path still checks timing, ambiguity and cooldown. */
    if (h->used == 5 && best == 2093) {
        r1_peak *p = h->peaks;
        if (p[0].best == 1462 && p[1].best == 2093 && !p[1].uncertain_run &&
            p[2].soft_xiao && p[3].soft_xiao && p[4].best == 1462 && !p[4].soft_xiao &&
            p[1].frame - p[0].frame >= 3 && p[1].frame - p[0].frame <= 6 &&
            p[4].frame - p[1].frame <= 5 && frame - p[4].frame >= 3 &&
            frame - p[4].frame <= 6 && !r1_close_wo(scores, packed) &&
            r1_score(scores,2093,packed) - scores[0] > 3.0) {
            p[3] = p[4];
            --h->used;
        }
    }
#endif
    if (h->used == 5) {
        memmove(h->peaks, h->peaks + 1, 4 * sizeof(r1_peak));
        --h->used;
    }
    h->peaks[h->used++] = (r1_peak){.frame=frame, .best=best,
        .alternative=r1_alternative(scores, best, packed)};
#if R1_K2_TRIPLE_X
    h->peaks[h->used-1].soft_xiao = best == 1462 &&
        r1_score(scores,1462,packed) - scores[0] <= 3.0;
#endif
#if R1_WEAK_REPEAT
    h->peaks[h->used-1].weak_repeat = !collapsed && best == 2093 &&
        r1_score(scores,2093,packed) - scores[0] <= 1.0;
#endif
#if R1_K1_OVERLAP
    h->peaks[h->used-1].weak_onset = r1_score(scores,1462,packed) - scores[0] <= 1.0;
#endif
#if R1_K2_AMBIGUOUS
    if (best == 2093) {
        h->peaks[h->used-1].close_wo = r1_close_wo(scores, packed);
#if R1_K2_CONTEXT
        h->peaks[h->used-1].uncertain_run =
            r1_score(scores,2093,packed) - scores[0] <= 1.0 || r1_wo_within(scores, packed, 1.0);
#endif
    }
#if R1_K2_ISOLATED
    if (best == 2093 && h->used >= 2) {
        r1_peak *pair = h->peaks + h->used - 2;
        pair[1].isolated = pair[0].best == 1462 && pair[0].isolated &&
                           pair[1].close_wo && r1_score(scores,2093,packed) - scores[0] <= 5.0;
    }
#endif
#if R1_K2_WU
    if (best == 2093 && h->peaks[h->used-1].close_wo) {
        unsigned other = packed ? (unsigned)scores[R1_OTHER_ID] : 1;
        for (unsigned i = 2; !packed && i < FSMN_VOCABULARY_SIZE; ++i)
            if (i != 1027 && i != 1401 && i != 1462 && i != 2093 &&
                scores[i] > scores[other]) other = i;
        h->peaks[h->used-1].near_wu =
            (other == 1164 || other == 1229 || other == 1479) &&
            r1_score(scores,2093,packed) - r1_score(scores,other,packed) <= 1.0;
    }
#endif
#if R1_K2_INNER
    r1_peak *current = &h->peaks[h->used-1];
#if R1_K2_XIAO
    if (best == 1462 && current->alternative == 2093) {
        double wo = r1_score(scores, 2093, packed);
        current->xiao_with_wo = r1_score(scores, best, packed) - wo <= 2.0 &&
                                wo - scores[0] >= 2.0 && r1_terminal_margin(scores, packed, 0);
    }
#endif
    /* Do not reinterpret the WU rivals already guarded on K1. */
    if (best != 1027 && best != 1401 && best != 1462 && best != 2093 &&
        best != 1164 && best != 1229 && best != 1479 && current->alternative == 2093) {
        const double wo = r1_score(scores, 2093, packed);
        current->inner_wo = wo - scores[0] >= 2.0 &&
                            r1_score(scores, best, packed) - wo <= 2.0;
    }
#endif
#if R1_K2_ECHO
#if R1_K2_WEAK_X
    if (best == 2093 || (best != 1027 && best != 1401 && best != 1462 &&
                         best != 1164 && best != 1229 && best != 1479)) {
        double x = r1_score(scores, 1462, packed);
        double lead = r1_score(scores, best, packed) - x;
        r1_peak *peak = h->peaks + h->used - 1;
        peak->near_xiao = best == 2093 ?
            peak->alternative == 1462 && x - scores[0] >= 4.0 && lead <= 1.0 :
            x >= scores[0] - 0.5 && lead <= 1.0 &&
            r1_score(scores, best, packed) - scores[0] <= 2.0;
    }
#endif
    /* Non-command peak at the WO-to-XIAO transition. Require at least
     * one adjacent syllable above blank, with WO close to the winner. */
    if (best != 1027 && best != 1401 && best != 1462 && best != 2093) {
        double wo = r1_score(scores, 2093, packed);
        h->peaks[h->used-1].near_wo =
            (wo > scores[0] || r1_score(scores, 1462, packed) > scores[0]) &&
            r1_score(scores, best, packed) - wo <= 2.0;
    }
#endif
#endif
    const r1_peak *start = NULL;
#if R1_K2_REPEAT_RAPID
    int rapid_repeat = 0;
#endif
#if R1_REPEAT_REPAIR
    if (h->used == 5) {
        const r1_peak *p = h->peaks;
        if (p[0].best == 1462 && p[1].best == 2093 && p[2].best == 2093 &&
            p[3].best == 1462 && p[4].best == 2093 &&
            (p[2].frame - p[1].frame <= (R1_REPEAT_SIX ? 6u : 5u)
#if R1_WEAK_REPEAT
             || (p[2].weak_repeat && p[2].frame - p[1].frame == 6)
#endif
            ) &&
            frame - p[0].frame <= 40 &&
            r1_k2_pairs_fit(p[1].frame - p[0].frame, frame - p[3].frame) &&
            (!R1_K2_GAP || p[3].frame - p[2].frame <= 22)) {
            start = p;
            word = 2;
#if R1_K2_REPEAT_RAPID
            /* Same disjoint timing as exact K2, only if both copies of
             * the first WO were confident and the terminal WO is clear. */
            const uint64_t end = d->next_allowed[1];
            rapid_repeat = end >= FSMN_REFRACTORY_FRAMES && frame < end &&
                end - frame <= 20 && p[0].frame >= end - FSMN_REFRACTORY_FRAMES + 10 &&
                !p[1].uncertain_run && !p[2].uncertain_run && !p[4].close_wo;
#endif
        }
#if R1_SPLIT_PAIR
#if R1_K2_ECHO
#if R1_K2_WEAK_X
        if (!word && (p[0].best == 1462 || (p[0].best == 2093 && p[0].near_xiao)) &&
            p[1].best == 2093 && !p[1].close_wo &&
            p[2].best != 2093 && p[2].near_xiao &&
            p[3].best == 1462 && p[4].best == 2093 && !p[4].close_wo &&
            p[1].frame - p[0].frame >= 3 && p[1].frame - p[0].frame <= 6 &&
            p[2].frame - p[1].frame <= 2 && p[3].frame - p[2].frame <= 2 &&
            frame - p[3].frame >= 3 && frame - p[3].frame <= 6) {
            start = p;
            word = 2;
        }
#endif
        /* The additional peak must immediately follow the first WO.
         * Both outer gaps <= 6 also satisfy the pair and rhythm limits. */
        if (!word && p[0].best == 1462 && p[1].best == 2093 && p[2].near_wo &&
            p[3].best == 1462 && p[4].best == 2093 &&
            p[1].frame - p[0].frame <= 6 && frame - p[3].frame <= 6 &&
            p[2].frame - p[1].frame <= 2 && p[3].frame - p[1].frame <= 7) {
            start = p;
            word = 2;
        }
#endif
        /* Both pairs must be exact. Only a confirmed WO with a weak
         * onset can extend the XIAO transition by one frame. */
        if (!word && p[0].best == 1462 && p[1].best == 2093 &&
            p[3].best == 1462 && p[4].best == 2093 &&
            p[1].frame - p[0].frame <= 10 && p[4].frame - p[3].frame <= 10 &&
#if R1_K2_RHYTHM || R1_K2_AMBIGUOUS
            r1_k2_pairs_fit(p[1].frame - p[0].frame, frame - p[3].frame) &&
#endif
            (p[3].frame - p[1].frame <= 5
#if R1_K2_SPLIT_ONSET
             || (p[3].frame - p[1].frame == 6 && p[2].best == 1462 &&
                 p[1].weak_repeat && !p[1].uncertain_run)
#endif
            ) &&
            (p[2].best == 1462 || (p[2].best == 1600 &&
             p[2].frame - p[1].frame <= 2 && p[3].frame - p[2].frame <= 3))) {
            start = p;
            word = 2;
        }
#endif
    }
#endif
#if R1_COMPETITOR
    /* Both commands end in WO. Never turn a competing final syllable
     * (e.g. "wu") into a wake by accepting its runner-up. */
    if (!word && h->used >= 4 && best == 2093) {
        static const uint32_t words[2][4] = {{1027,1401,1462,2093},{1462,2093,1462,2093}};
        const r1_peak *p = h->peaks + h->used - 4;
        if (frame - p[0].frame <= 40 && p[2].frame - p[1].frame <= 20) {
#if R1_K2_INNER
            /* Only the first WO may be displaced. Preserve the ordinary
             * cooldown and consume the four peaks only after acceptance. */
            if (p[0].best == 1462 && p[1].inner_wo && p[2].best == 1462 &&
                p[2].frame - p[1].frame <= 12 && !p[3].close_wo) {
                const uint64_t a = p[1].frame - p[0].frame;
                const uint64_t b = frame - p[2].frame;
                if (a >= 4 && a <= 10 && b >= 4 && b <= 10 &&
                    (a > b ? a - b : b - a) <= 2) {
                    start = p;
                    word = 2;
                }
            }
#endif
#if R1_K2_XIAO
            /* Three XIAO peaks: only reinterpret the middle one, across
             * a break longer than both syllable pairs. Keep final WO exact. */
            if (p[0].best == 1462 && p[1].xiao_with_wo && p[2].best == 1462) {
                uint64_t a = p[1].frame - p[0].frame;
                uint64_t b = frame - p[2].frame;
                uint64_t gap = p[2].frame - p[1].frame;
                if (a >= 4 && a <= 10 && b >= 4 && b <= 10 &&
                    gap > a && gap > b && gap <= 16 &&
                    (a > b ? a - b : b - a) <= 2 &&
                    r1_terminal_margin(scores, packed, 0)) {
                    start = p;
                    word = 2;
                }
            }
#endif
            for (int k = 0; k < 2; ++k) {
                /* Require both syllable-pair endings to be exact. */
                if (p[1].best != words[k][1]) continue;
#if R1_K2_ALT_CONTEXT
                if (k == 1 && p[2].best != 1462 && p[1].uncertain_run &&
                    p[2].frame - p[1].frame > 12) continue;
#endif
#if R1_K1_TAIL_LIMIT
                if (k == 0 && frame - p[2].frame > 20u) continue;
#endif
#if R1_K1_GAP && R1_K1_LIMIT < 20
                if (k == 0 && p[2].frame - p[1].frame > R1_K1_LIMIT) continue;
#endif
                if (k == 1 && !r1_k2_pairs_fit(p[1].frame - p[0].frame,
                                               frame - p[2].frame)) continue;
                unsigned changes = 0;
                for (unsigned j = 0; j < 4; ++j) {
                    if (words[k][j] != p[j].best)
                        changes += words[k][j] == p[j].alternative ? 1u : 2u;
                }
                if (changes == 1) {
#if R1_PAIR_GAP
                    /* Only positions 0 and 2 can be substituted. Require
                     * the exact pair ending within 450 ms of that peak. */
                    unsigned j = p[0].best != words[k][0] ? 0u : 2u;
                    if (p[j + 1].frame - p[j].frame > 15u) continue;
#endif
                    if (word) return 0; /* two plausible words */
                    start = p;
                    word = k + 1;
                }
            }
        }
    }
#endif
#if R1_K2_FIRST_BLANK
    if (!word && best == 2093 && h->used >= 3) {
        const r1_peak *p = h->peaks + h->used - 3;
        uint64_t span = p[1].frame - p[0].frame, last = frame - p[1].frame;
        if (p[0].best == 1462 && p[1].best == 1462 && p[0].blank_evidence &&
            !p[2].close_wo && last >= 5 && last <= 10) {
            unsigned positions = p[0].blank_evidence;
#if R1_K2_EARLY_WO
            /* A four-frame break also occurs on a shortened first syllable.
             * Study a longer break with the ordinary four-point final margin. */
            if ((positions & (1u << 12)) && span >= (R1_K2_EARLY_SPACED ? 9u : 8u) &&
                span <= 20 && last <= 6 &&
                r1_score(scores,2093,packed) - scores[0] > (R1_K2_EARLY_SPACED ? 4.0 : 6.0)) {
                start = p;
                word = 2;
            }
#endif
#if R1_K2_FIRST_WU
            if (r1_score(scores,2093,packed) - scores[0] > 4.0)
                positions |= positions >> 6;
#endif
            for (unsigned first = 5; first <= 10; ++first) {
                if ((positions & (1u << (first-5))) &&
                    span >= first + 4 && span <= first + 16 &&
                    first <= last + 2 && last <= first + 2) {
                    start = p;
                    word = 2;
                    break;
                }
            }
        }
    }
#endif
#if R1_K2_BLANK
    if (!word && best == 2093 && h->used >= 3) {
        const r1_peak *p = h->peaks + h->used - 3;
        if (p[0].best == 1462 && p[1].best == 2093 && p[1].blank_evidence &&
#if !R1_K2_MARGIN
            !p[2].close_wo &&
#endif
            frame - p[0].frame <= 40) {
#if R1_K2_MARGIN
            const int strong = !p[2].close_wo || r1_terminal_margin(scores, packed, p[1].xiao_deficit);
#else
            const int strong = 1; /* The original check above already passed. */
#endif
            uint64_t a = p[1].frame - p[0].frame;
            uint64_t b = frame - p[1].frame - p[1].blank_evidence;
            /* Longer delays also admitted partial repeats of the first WO. */
            if (strong && a >= 4 && a <= 10 && b >= 3 && b <= 5 && r1_k2_pairs_fit(a,b)) {
                start = p;
                word = 2;
            }
#if R1_K2_LONG_PAIR
            if (p[1].clear_xiao && !p[2].close_wo &&
                r1_score(scores,2093,packed) - scores[0] > 2.0 &&
                a >= 7 && a <= 10 && b >= 6 && b <= 9 &&
                a <= b + 2 && b <= a + 2 && r1_k2_pairs_fit(a,b)) {
                start = p;
                word = 2;
            }
#endif
        }
    }
#endif
#if R1_K1_BRIDGE
    /* A rival immediately after XIAO may carry WO evidence. Wait for
     * a separate, unambiguous final WO. Never promote the rival itself. */
    if (!word && h->used == 5 && best == 2093) {
        const r1_peak *p = h->peaks;
        if (p[0].best == 1027 && p[1].best == 1401 && p[2].best == 1462 &&
            p[3].inner_wo && p[3].best != 1600 && !p[4].close_wo &&
            p[3].frame - p[2].frame == 1 && frame - p[3].frame <= 3 &&
            p[2].frame - p[1].frame <= R1_K1_LIMIT &&
            p[1].frame - p[0].frame <= 20 && frame - p[0].frame <= 40) {
            start = p;
            word = 1;
        }
    }
#endif
    if (!word) return 0;
    if (frame < d->next_allowed[word - 1]
#if R1_K2_REPEAT_RAPID
        && !(word == 2 && rapid_repeat)
#endif
    ) return 0;
#if R1_K2_AMBIGUOUS
    if (word == 2 && r1_uncertain_pair(start, frame - h->peaks[h->used-2].frame)) {
#if R1_K2_CONSUME
        d->used = h->used = 0;
#endif
        return 0;
    }
#endif
    d->next_allowed[word - 1] = frame + FSMN_REFRACTORY_FRAMES;
    d->token_frames[0] = start->frame;
    d->used = 0;
    h->used = 0;
    return word;
}

static int r1_repair_step(r1_history *h, fsmn_detector *d, uint64_t frame,
                          uint32_t best, const double *scores, int packed) {
#if R1_WU_GUARD
    const uint64_t limit = d->next_allowed[0];
#if R1_K1_OVERLAP
    /* Capture before r1_propose consumes the history. Bind the veto to
     * the same prefix so an unrelated suffix cannot suppress a hit. */
    uint64_t weak_start = frame;
    if (best == 2093 && h->used >= 3) {
        const r1_peak *p = h->peaks + h->used - 3;
        if (p[0].best == 1027 && p[1].best == 1401 && p[2].weak_onset &&
            ((p[2].best == 1462 && p[1].frame - p[0].frame > 20) ||
             (p[2].alternative == 1462 && p[2].best != 1462)))
            weak_start = p[0].frame;
    }
#endif
#if R1_HUA_GAP
    /* An accepted suffix consumes the history in r1_propose. Keep only
     * the start of an exact prefix, then verify it against the event. */
    uint64_t stretched_start = frame;
    if (best == 2093 && h->used >= 3) {
        const r1_peak *p = h->peaks + h->used - 3;
        uint64_t tail = frame - p[2].frame;
        if (p[0].best == 1027 && p[1].best == 1401 && p[2].best == 1462 &&
            tail >= 10 && tail - 3 >= p[1].frame - p[0].frame &&
            tail - 3 >= p[2].frame - p[1].frame)
            stretched_start = p[0].frame;
    }
#endif
#endif
#if R1_WEAK_TRANSITION
    /* Only an onset in the immediately preceding frame counts. */
    const unsigned adjacent = h->weak_xiao;
    h->weak_xiao = best == 1462 && d->previous != best &&
                    r1_score(scores,1462,packed) - scores[0] <= 2.0;
#if R1_HAO_COMPETITOR
    /* Check before r1_propose appends XIAO or consumes the history. */
    if (h->weak_xiao)
        h->weak_xiao = h->used && h->peaks[h->used-1].best == 1401 &&
                       h->peaks[h->used-1].alternative == 1462;
#endif
#endif
    int word = r1_propose(h, d, frame, best, scores, packed);
#if R1_WU_GUARD
    if (word == 1) {
        /* Compare the strongest non-keyword class only, on both dense
         * observers and screened replay. R1 indices exclude the leading
         * silence entry in the fixture. Keep rejected tokens consumed. */
        unsigned other = packed ? (unsigned)scores[R1_OTHER_ID] : 1;
        for (unsigned i = 2; !packed && i < FSMN_VOCABULARY_SIZE; ++i) {
            if (i == 1027 || i == 1401 || i == 1462 || i == 2093) continue;
            if (scores[i] > scores[other]) other = i;
        }
        double wo = r1_score(scores,2093,packed);
        int reject = (other == 1164 || other == 1479) &&
                     wo - r1_score(scores,other,packed) <= 4.0;
#if R1_K1_OVERLAP
        if (weak_start != frame && weak_start == d->token_frames[0]) reject = 1;
#endif
#if R1_HUA_GAP
        if (other == 2330 && stretched_start != frame && stretched_start == d->token_frames[0] &&
            wo - r1_score(scores,other,packed) <= 4.0) reject = 1;
#endif
#if R1_WEAK_TRANSITION
        if (adjacent && wo - r1_score(scores,1462,packed) <= 2.0) reject = 1;
#endif
#if R1_WU_PAIR
        double rival = packed ? scores[R1_WU_SCORE] : r1_wu_score(scores);
        if (rival != -DBL_MAX && wo - rival <= R1_WU_LIMIT) reject = 1;
#endif
        if (reject) {
            d->next_allowed[0] = limit;
            return 0;
        }
    }
#endif
    return word;
}
#endif
