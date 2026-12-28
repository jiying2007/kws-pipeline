#ifndef R1_TRANSDUCER_REVIEW_H
#define R1_TRANSDUCER_REVIEW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum r1_review_decision {
    R1_REVIEW_INVALID = -1,
    R1_REVIEW_REJECT,
    R1_REVIEW_ACCEPT,
    R1_REVIEW_NEEDS_BEAM
};

enum { R1_REVIEW_PATH_GROUPS = 4, R1_REVIEW_BEAM_WIDTH = 4, R1_REVIEW_MAX_FRAMES = 256,
       R1_REVIEW_PRONUNCIATIONS = 18, R1_REVIEW_TOKENS_PER_PATH = 8, R1_REVIEW_VOCABULARY = 263 };

typedef struct {
    float score, weakest;
    int end_frame;
} r1_review_path_score;

typedef struct {
    /* All samples use the encoder segment's origin, with no synthetic padding. */
    uint64_t crop_sample, start_sample, end_sample, ready_sample;
    unsigned word; /* 1 for 你好小窝, 2 for 小窝小窝 */
    int sandhi;
    /* Target 1, target 2, near word 1, near word 2. Frame indices are crop-relative. */
    r1_review_path_score paths[R1_REVIEW_PATH_GROUPS];
} r1_review_candidate;

typedef struct {
    const uint16_t *tokens;
    const uint16_t *frames; /* strictly increasing crop-relative encoder frames */
    size_t count;
    double gain;
} r1_review_beam_path;

typedef struct { int16_t older, newer; } r1_review_decoder_context;

typedef struct {
    float held; /* logaddexp(blank, unknown) */
    float token[R1_REVIEW_VOCABULARY]; /* float32 log probabilities */
} r1_review_frame_scores;

typedef struct {
    uint16_t tokens[R1_REVIEW_MAX_FRAMES], frames[R1_REVIEW_MAX_FRAMES];
    size_t count;
    double gain;
} r1_review_beam_storage;

/* Returns zero and fills one row per context. The last context of every
 * batch is (-1, 0) and supplies the neutral silence score for that frame. */
typedef int (*r1_review_frame_provider)(void *context, size_t frame,
    const r1_review_decoder_context *prefixes, size_t count, r1_review_frame_scores *scores);

/* Decodes the candidate window using the shared encoder frames. Output is
 * in descending score order, with token sequence as the tie-breaker. */
int r1_review_decode_beam(size_t frame_count, r1_review_frame_provider provider,
    void *context, r1_review_beam_storage result[R1_REVIEW_BEAM_WIDTH], size_t *result_count);

/* Frozen order for projecting the decoder at each pronunciation prefix. */
extern const uint16_t r1_review_pronunciations[R1_REVIEW_PRONUNCIATIONS][R1_REVIEW_TOKENS_PER_PATH];

/* Computes the four best constrained paths. Held and emitted are float32
 * tensors ordered by encoder frame, pronunciation, then prefix (9 held
 * and 8 emitted values). Only frames supplied by the caller are used. */
int r1_review_score_paths(r1_review_candidate *candidate, const float *held,
    const float *emitted, size_t frame_count);
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
/* Report the weakest non-initial emission of the winning greeting path. */
int r1_review_score_paths_with_greeting(r1_review_candidate *candidate, const float *held,
    const float *emitted, size_t frame_count, float *noninitial);
#endif

/* These decisions cover the acoustic score only. Terminal PCM and stream
 * arbitration remain the caller's responsibility. On invalid input, probability
 * is untouched. A valid candidate without a complete target alignment is rejected
 * with probability zero. Full review expects one to four paths in descending score order. */
enum r1_review_decision r1_review_quick(const r1_review_candidate *candidate, double *probability);
enum r1_review_decision r1_review_full(const r1_review_candidate *candidate,
    const r1_review_beam_path *beam, size_t beam_count, double *probability);

#ifdef __cplusplus
}
#endif
#endif
