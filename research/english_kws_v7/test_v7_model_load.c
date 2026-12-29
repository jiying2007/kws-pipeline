#include "v7_kws_stream.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void put_u32(uint8_t *dst, uint32_t value)
{
    dst[0] = (uint8_t)(value & 0xffu);
    dst[1] = (uint8_t)((value >> 8) & 0xffu);
    dst[2] = (uint8_t)((value >> 16) & 0xffu);
    dst[3] = (uint8_t)((value >> 24) & 0xffu);
}

static void record_frame(void *user, const float logits[4], uint64_t frame,
                         uint64_t clock, const en_v7_ctc_event *event)
{
    unsigned *callbacks = user;
    (void)logits; (void)frame; (void)clock; (void)event;
    ++*callbacks;
}

int main(void)
{
    uint8_t *pack = (uint8_t *)calloc(EN_V7_KWS_PACK_BYTES, 1u);
    en_v7_kws_model *model = (en_v7_kws_model *)calloc(1u, en_v7_kws_model_bytes());
    en_v7_kws_stream *stream = (en_v7_kws_stream *)calloc(1u, en_v7_kws_stream_bytes());
    en_v7_kws_model *other = (en_v7_kws_model *)calloc(1u, en_v7_kws_model_bytes());
    en_v7_kws_stream *independent = (en_v7_kws_stream *)calloc(1u, en_v7_kws_stream_bytes());
    const int16_t pcm[EN_V7_KWS_FFT] = {0};
    float *values;
    size_t index;
    int status;
    unsigned callbacks = 0u;
    if (pack == NULL || model == NULL || stream == NULL ||
        other == NULL || independent == NULL) return 1;
    memcpy(pack, "KWSV7C01", 8u);
    put_u32(pack + 8u, 1u);
    put_u32(pack + 12u, 54236u);
    values = (float *)(void *)(pack + 16u);
    for (index = 43876u; index < 43876u + 257u * 40u; ++index) values[index] = 0.01f;
    for (index = 43876u + 257u * 40u + 40u; index < EN_V7_KWS_FLOATS; ++index) values[index] = 1.0f;
    status = en_v7_kws_model_load(model, pack, EN_V7_KWS_PACK_BYTES, 1u);
    if (status != EN_V7_KWS_OK || model->candidate_id != 1u) return 2;
    status = en_v7_kws_stream_init(stream, model, 16000u, 800u);
    if (status != EN_V7_KWS_OK) return 3;
    status = en_v7_kws_model_load(model, pack, EN_V7_KWS_PACK_BYTES, 2u);
    if (status != EN_V7_KWS_OK || model->candidate_id != 2u) return 4;
    status = en_v7_kws_model_load(model, pack, EN_V7_KWS_PACK_BYTES, 3u);
    if (status == EN_V7_KWS_OK) return 5;
    /* A late pack rejection invalidates only the storage supplied to the
     * loader; it must not invalidate any unrelated model or its stream. */
    if (en_v7_kws_model_load(model, pack, EN_V7_KWS_PACK_BYTES, 2u) != EN_V7_KWS_OK ||
        en_v7_kws_model_load(other, pack, EN_V7_KWS_PACK_BYTES, 2u) != EN_V7_KWS_OK ||
        en_v7_kws_stream_init(stream, model, 16000u, 800u) != EN_V7_KWS_OK ||
        en_v7_kws_stream_init(independent, other, 16000u, 800u) != EN_V7_KWS_OK) return 6;
    put_u32(pack + EN_V7_KWS_PACK_BYTES - 4u, UINT32_C(0x7fc00000));
    if (en_v7_kws_model_load(model, pack, EN_V7_KWS_PACK_BYTES, 2u) != EN_V7_KWS_BAD_MODEL ||
        en_v7_kws_feed(stream, pcm, EN_V7_KWS_FFT, 0u, record_frame, &callbacks) != EN_V7_KWS_BAD_STATE ||
        en_v7_kws_feed(independent, pcm, EN_V7_KWS_FFT, 0u, record_frame, &callbacks) != EN_V7_KWS_OK ||
        independent->frame_index != 1u || callbacks != 1u) return 7;
    /* A successful same-ID reload must not retroactively revive a stream
     * after a failed attempt to replace its pack. */
    put_u32(pack + EN_V7_KWS_PACK_BYTES - 4u, UINT32_C(0x3f800000));
    if (en_v7_kws_model_load(model, pack, EN_V7_KWS_PACK_BYTES, 2u) != EN_V7_KWS_OK ||
        en_v7_kws_feed(stream, pcm, EN_V7_KWS_FFT, 0u, record_frame, &callbacks) != EN_V7_KWS_BAD_STATE ||
        stream->frame_index != 0u || stream->next_sample != 0u ||
        en_v7_kws_stream_init(stream, model, 16000u, 800u) != EN_V7_KWS_OK ||
        en_v7_kws_feed(stream, pcm, EN_V7_KWS_FFT, 0u, record_frame, &callbacks) != EN_V7_KWS_OK ||
        stream->frame_index != 1u || callbacks != 2u) return 8;
    free(independent);
    free(other);
    free(stream);
    free(model);
    free(pack);
    return 0;
}
