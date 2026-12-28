#ifndef R1_WORD_PATH_H
#define R1_WORD_PATH_H

#include <stdint.h>

enum {
    R1_WORD_STATES = 7,
    R1_WORD_FRAMES = 41,
    R1_WORD_TARGETS = 2,
    R1_WORD_TOKENS = 4,
    R1_WORD_EVIDENCE = 9,
};

typedef struct {
    double cost[R1_WORD_TARGETS][R1_WORD_STATES][R1_WORD_FRAMES];
    uint32_t peaks[R1_WORD_TARGETS][R1_WORD_STATES][R1_WORD_FRAMES];
    float target_scores[R1_WORD_TOKENS][R1_WORD_FRAMES];
    double losses[R1_WORD_EVIDENCE][R1_WORD_FRAMES];
    uint64_t next_allowed[R1_WORD_TARGETS];
    uint64_t supplemental_end[R1_WORD_TARGETS];
    uint64_t last_end;
    unsigned has_event;
    unsigned supplemental_words;
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    uint64_t forward_first;
    int forward_pending;
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
    int forward_emitted;
#endif
#endif
#ifdef R1_ADLA_RESEARCH_K2_SOFT_PATH
    uint64_t soft_first;
    int soft_pending;
#endif
#ifdef R1_ADLA_RESEARCH_K2_REPEAT_PENDING
    struct {
        uint64_t frame;
        unsigned token;
        float wo_contrast;
    } repeat_peaks[5];
    uint64_t repeat_first;
    unsigned repeat_used;
    unsigned repeat_previous;
    int repeat_pending;
#endif
} r1_word_path;

/* Call once per consecutive frame. Zero the state when starting a new segment. */
int r1_word_path_step(r1_word_path *path, uint64_t frame, unsigned best,
                      const float *logits, int original, uint64_t *first);

#ifdef R1_ADLA_RESEARCH_NATIVE_TERMINAL_PREVIEW
typedef int (*r1_word_preview_permit)(void *user, unsigned word, uint64_t first_frame);
int r1_word_path_step_with_preview(r1_word_path *path, uint64_t frame, unsigned best,
    const float *logits, int original, uint64_t *first, r1_word_preview_permit permit, void *user);
#endif

#endif
