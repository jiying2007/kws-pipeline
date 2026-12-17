#include "v7_kws_scored.h"

#define STREAM_MAGIC UINT32_C(0x534b5731)

typedef struct {
    en_v7_kws_scored_stream *stream;
    en_v7_kws_scored_callback callback;
    void *user;
    int status;
} scored_callback_context;

size_t en_v7_kws_scored_stream_bytes(void) { return sizeof(en_v7_kws_scored_stream); }

int en_v7_kws_scored_init(en_v7_kws_scored_stream *s, const en_v7_kws_model *m,
                          const en_v7_ctc_scored_parameters *p)
{
    int status;
    if (!s) return EN_V7_KWS_BAD_ARGUMENT;
    s->magic = 0u;
    if (!m || en_v7_ctc_scored_validate(p) != EN_V7_CTC_OK) return EN_V7_KWS_BAD_ARGUMENT;
    status = en_v7_kws_stream_init(&s->acoustic, m, UINT64_MAX / 2u, 0u);
    if (status != EN_V7_KWS_OK) return status;
    if (en_v7_ctc_scored_init(&s->decoder, m->candidate_id, p) != EN_V7_CTC_OK)
        return EN_V7_KWS_BAD_DECODER;
    s->magic = STREAM_MAGIC;
    return EN_V7_KWS_OK;
}

int en_v7_kws_scored_reset(en_v7_kws_scored_stream *s)
{
    int status;
    if (!s || s->magic != STREAM_MAGIC) return EN_V7_KWS_BAD_STATE;
    status = en_v7_kws_stream_reset(&s->acoustic);
    if (status != EN_V7_KWS_OK) return status;
    return en_v7_ctc_scored_reset(&s->decoder) == EN_V7_CTC_OK ? EN_V7_KWS_OK : EN_V7_KWS_BAD_DECODER;
}

int en_v7_kws_scored_discontinuity(en_v7_kws_scored_stream *s, uint64_t next_sample)
{
    int status;
    if (!s || s->magic != STREAM_MAGIC) return EN_V7_KWS_BAD_STATE;
    status = en_v7_kws_discontinuity(&s->acoustic, next_sample);
    if (status != EN_V7_KWS_OK) return status;
    return en_v7_ctc_scored_discontinuity(&s->decoder, next_sample) == EN_V7_CTC_OK
               ? EN_V7_KWS_OK : EN_V7_KWS_BAD_DECODER;
}

static void on_frame(void *user, const float logits[4], uint64_t frame,
                     uint64_t clock, const en_v7_ctc_event *legacy)
{
    scored_callback_context *context = (scored_callback_context *)user;
    en_v7_ctc_scored_event event;
    (void)legacy;
    if (context->status != EN_V7_KWS_OK) return;
    if (en_v7_ctc_scored_accept(&context->stream->decoder, logits, clock, &event) != EN_V7_CTC_OK) {
        context->status = EN_V7_KWS_BAD_DECODER;
        return;
    }
    if (context->callback) context->callback(context->user, logits, frame, clock, &event);
}

int en_v7_kws_scored_feed(en_v7_kws_scored_stream *s, const int16_t *pcm,
                          size_t count, uint64_t first_sample,
                          en_v7_kws_scored_callback callback, void *user)
{
    scored_callback_context context;
    int status;
    if (!s || s->magic != STREAM_MAGIC) return EN_V7_KWS_BAD_STATE;
    context.stream = s; context.callback = callback; context.user = user; context.status = EN_V7_KWS_OK;
    status = en_v7_kws_feed(&s->acoustic, pcm, count, first_sample, on_frame, &context);
    if (status != EN_V7_KWS_OK) {
        if (status == EN_V7_KWS_BAD_NUMERIC || status == EN_V7_KWS_BAD_DECODER) s->magic = 0u;
        return status;
    }
    if (context.status != EN_V7_KWS_OK) s->magic = 0u; /* fail closed after a consumed bad frame */
    return context.status;
}
