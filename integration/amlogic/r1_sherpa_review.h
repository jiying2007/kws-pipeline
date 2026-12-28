#ifndef R1_SHERPA_REVIEW_H
#define R1_SHERPA_REVIEW_H

#include "r1_transducer_review.h"
#include "sherpa-onnx/c-api/c-api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct r1_sherpa_review r1_sherpa_review;
enum { R1_SHERPA_REVIEW_PREROLL_SAMPLES = 2560 };

typedef struct {
    double probability;
    int used_beam;
} r1_sherpa_review_result;

typedef struct {
    unsigned word;
    int sandhi;
    uint64_t start_sample, end_sample;
} r1_sherpa_proposal;

/* Convert the pinned Zipformer's token timestamps to its 40 ms frame grid.
 * Returns 1 for a proposal, 0 for an empty result, or -1 for invalid data. */
int r1_sherpa_review_proposal(const SherpaOnnxKeywordResult *result,
    uint64_t available_sample, r1_sherpa_proposal *proposal);

/* Both objects are borrowed and must outlive the wrapper. One wrapper owns
 * the review state for one fresh OnlineStream. Recreate it on capture gaps.
 * The caller must serialize all access to this spotter and stream. */
r1_sherpa_review *r1_sherpa_review_create(const SherpaOnnxKeywordSpotter *spotter,
    const SherpaOnnxOnlineStream *stream);
void r1_sherpa_review_destroy(r1_sherpa_review *review);

/* Decode at most one ready encoder batch. Multiple batches can share an
 * available sample after a single PCM submission. Sample positions use the
 * current capture segment's origin. Returns 1 for a batch, 0 when no batch
 * is ready, and -1 if the encoder handoff fails. */
int r1_sherpa_review_decode(r1_sherpa_review *review, uint64_t available_sample);

#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
/* Return the complete secondary K2 span from the most recent encoder batch. */
int r1_sherpa_review_shadow(const r1_sherpa_review *review, r1_sherpa_proposal *proposal);
#endif

#ifdef R1_ADLA_RESEARCH_K2_LEXICAL
/* Consume the latest decoded encoder batch once on the segment sample clock. */
int r1_sherpa_review_lexical_repeat(r1_sherpa_review *review, r1_sherpa_proposal *proposal);
#ifdef R1_ADLA_RESEARCH_K2_VOWEL_ANTECEDENT
int r1_sherpa_review_lexical_tail_supported(const r1_sherpa_review *review, uint64_t end_sample);
#endif
#endif

/* The caller supplies candidate coordinates on the same sample clock. No
 * encoder frame delivered after ready_sample is visible to the reviewer. */
enum r1_review_decision r1_sherpa_review_score(r1_sherpa_review *review,
    unsigned word, int sandhi, uint64_t start_sample, uint64_t end_sample,
    uint64_t ready_sample, r1_sherpa_review_result *result);
#ifdef R1_ADLA_RESEARCH_SHERPA_K1_WU_VETO
/* Return 1 for a strong competing terminal vowel, or 0 to keep the proposal. */
int r1_sherpa_review_greeting_wu_veto(r1_sherpa_review *review, uint64_t start_sample,
    uint64_t end_sample, uint64_t ready_sample);
#endif
#ifdef R1_ADLA_RESEARCH_SHERPA_K1_NEAR
/* Read only after a successful first-word review of the same proposal. */
int r1_sherpa_review_greeting_near_wins(const r1_sherpa_review *review);
#endif

#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
/* Recheck the latest encoder batch. Returns 2 for the contrast-path result. */
int r1_sherpa_review_rescan_greeting(r1_sherpa_review *review, uint64_t ready,
    r1_sherpa_proposal *proposal, r1_sherpa_review_result *score,
    int (*probe)(void *, const r1_sherpa_proposal *, float *), void *pcm);
#endif
/* Scan newly decoded batches on the PCM clock. Returns -1 on a cache failure,
 * zero for no candidate and a positive proposal type for PCM guards. */
int r1_sherpa_review_repeat(r1_sherpa_review *review, uint64_t ready,
    r1_sherpa_proposal *proposal, r1_sherpa_review_result *score,
    uint64_t token_samples[R1_REVIEW_TOKENS_PER_PATH]);
#ifdef R1_ADLA_RESEARCH_REPEAT_FALLBACK
#ifdef R1_ADLA_RESEARCH_REPEAT_MIDGAP
enum { R1_SHERPA_REPEAT_MIDGAP = 2 };
#endif
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
enum { R1_SHERPA_SHORT_REPEAT = 3 };
#endif
/* Evaluate a same-batch alternative only after the primary fails and the
 * caller confirms the tail using PCM through ready. The sample clock is
 * unchanged. R1_SHERPA_REPEAT_MIDGAP selects a distinct PCM gap limit.
 * R1_SHERPA_SHORT_REPEAT carries short-path evidence to candidate merge. */
int r1_sherpa_review_repeat_with_tail_check(r1_sherpa_review *review, uint64_t ready,
    r1_sherpa_proposal *proposal, r1_sherpa_review_result *score,
    uint64_t token_samples[R1_REVIEW_TOKENS_PER_PATH],
    int (*tail_ok)(const void *, const r1_sherpa_proposal *), const void *pcm);
#endif
#endif

#ifdef __cplusplus
}
#endif
#endif
