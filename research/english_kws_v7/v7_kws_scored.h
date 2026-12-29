#ifndef ENGLISH_V7_KWS_SCORED_H
#define ENGLISH_V7_KWS_SCORED_H

#include "v7_kws_stream.h"
#include "v7_ctc_scored.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Separate caller-owned wrapper: no changes to the historical stream ABI. */
typedef struct {
    uint32_t magic;
    en_v7_kws_stream acoustic;
    en_v7_ctc_scored_state decoder;
} en_v7_kws_scored_stream;

typedef void (*en_v7_kws_scored_callback)(
    void *user, const float logits[4], uint64_t frame_index,
    uint64_t available_after_sample, const en_v7_ctc_scored_event *event);

size_t en_v7_kws_scored_stream_bytes(void);
/* A failed initialization invalidates any previous stream in this storage. */
int en_v7_kws_scored_init(en_v7_kws_scored_stream *stream, const en_v7_kws_model *model,
                          const en_v7_ctc_scored_parameters *parameters);
int en_v7_kws_scored_reset(en_v7_kws_scored_stream *stream);
int en_v7_kws_scored_discontinuity(en_v7_kws_scored_stream *stream, uint64_t next_sample);
int en_v7_kws_scored_feed(en_v7_kws_scored_stream *stream, const int16_t *pcm,
                          size_t count, uint64_t first_sample,
                          en_v7_kws_scored_callback callback, void *user);
#ifdef __cplusplus
}
#endif

#endif
