#ifndef R1_SHERPA_PCM_H
#define R1_SHERPA_PCM_H

#include "r1_adla_capture.h"
#include "r1_sherpa_review.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct r1_sherpa_pcm r1_sherpa_pcm;

#ifdef R1_ADLA_RESEARCH_K2_VOWEL_ANTECEDENT
enum { R1_SHERPA_LEXICAL_TAIL_SUPPORTED = 1 << 1 };
#endif

typedef struct {
    uint64_t segment, start_sample, end_sample, ready_sample;
    unsigned word;
    char tag[3];
    enum r1_review_decision decision;
    r1_sherpa_review_result score;
    int has_terminal;
    float terminal;
    double decode_ms, review_ms;
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    int relaxed_repeat;
#endif
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
    int short_repeat;
#endif
#ifdef R1_ADLA_RESEARCH_K2_LEXICAL
    int lexical_repeat;
#endif
} r1_sherpa_pcm_event;

typedef struct {
    uint64_t decoded, candidates, accepted;
    double decode_ms, review_ms;
} r1_sherpa_pcm_stats;

typedef int (*r1_sherpa_pcm_event_fn)(void *user, const r1_sherpa_pcm_event *event);

/* Load the calibrated dual-word PCM configuration from the caller's pinned
 * model files. Destroy the returned spotter after all PCM sessions end. */
const SherpaOnnxKeywordSpotter *r1_sherpa_pcm_create_spotter(const char *encoder,
    const char *decoder, const char *joiner, const char *tokens);

/* One serialized owner. The spotter must outlive this object. The callback
 * borrows the event for this call and must not re-enter the PCM session.
 * ready_sample identifies the reviewed PCM, not its eventual delivery time. */
r1_sherpa_pcm *r1_sherpa_pcm_create(const SherpaOnnxKeywordSpotter *spotter,
    int terminal_pcm, r1_sherpa_pcm_event_fn callback, void *user);
void r1_sherpa_pcm_destroy(r1_sherpa_pcm *pcm);

/* The span must describe the exact committed PCM16LE block. A new segment
 * discards the old partial block and review state. Stale spans and gaps
 * within a segment are rejected. Only finish processes a short tail. */
int r1_sherpa_pcm_push(r1_sherpa_pcm *pcm, const r1_adla_capture_span *span,
    const void *bytes, size_t count);
int r1_sherpa_pcm_finish(r1_sherpa_pcm *pcm);
r1_sherpa_pcm_stats r1_sherpa_pcm_get_stats(const r1_sherpa_pcm *pcm);

#ifdef __cplusplus
}
#endif
#endif
