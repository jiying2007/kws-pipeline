#ifndef R1_SHERPA_DELIVERY_H
#define R1_SHERPA_DELIVERY_H

#include "r1_sherpa_worker.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t reviewed, stale;
    /* Reviewed PCM dependency point during the synchronous merge callback. */
    uint64_t callback_ready_sample;
} r1_sherpa_delivery_stats;

#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
static inline unsigned r1_sherpa_candidate_evidence(const r1_sherpa_pcm_event *event)
{
#ifdef R1_ADLA_RESEARCH_K2_LEXICAL
    if (event->word == 2 && event->lexical_repeat) {
#ifdef R1_ADLA_RESEARCH_K2_VOWEL_ANTECEDENT
        if (event->lexical_repeat & R1_SHERPA_LEXICAL_TAIL_SUPPORTED)
            return R1_CANDIDATE_LEXICAL_REPEAT | R1_CANDIDATE_LEXICAL_TAIL_SUPPORTED;
#endif
        return R1_CANDIDATE_LEXICAL_REPEAT;
    }
#endif
    unsigned evidence = 0;
#ifdef R1_ADLA_RESEARCH_K1_SHORT_SEPARATION
    if (event->word == 1 && event->score.probability >= .80 && event->has_terminal && event->terminal >= .20f)
        evidence |= R1_CANDIDATE_CONFIRMED_SHORT_GREETING;
#endif
#ifdef R1_ADLA_RESEARCH_K1_SHORT_CHAIN
    if (event->word == 1 && event->score.probability >= .90 && event->has_terminal && event->terminal >= 0.f)
        evidence |= R1_CANDIDATE_SHORT_GREETING_FOLLOWUP;
#endif
    if (event->word == 1 && event->score.probability >= .72 && event->has_terminal && event->terminal >= -.45f)
        evidence |= R1_CANDIDATE_SHORT_GREETING;
    if (event->word == 1 && event->score.probability >= .70 && event->has_terminal && event->terminal >= .20f)
        evidence |= R1_CANDIDATE_SHORT_GREETING;
    if (event->word == 2 && event->score.probability >= .95)
        evidence |= R1_CANDIDATE_VERIFIED_REPEAT;
    if (event->word == 2 && event->relaxed_repeat)
        evidence |= R1_CANDIDATE_RELAXED_REPEAT;
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
    if (event->word == 2 && event->short_repeat)
        evidence |= R1_CANDIDATE_SHORT_REPEAT;
#endif
    return evidence;
}
#endif

/* Called by the serialized ADLA owner after a successful native PCM feed.
 * Snapshots the worker queue, sorts events that share this delivery clock,
 * and submits them through native merge. Staleness is counted and skipped. */
int r1_sherpa_deliver_pending(r1_sherpa_worker *worker, r1_adla_stream *stream,
    uint64_t max_wait_samples, r1_sherpa_delivery_stats *stats);

#ifdef __cplusplus
}
#endif
#endif
