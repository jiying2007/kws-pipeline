#include "v7_capture_binding.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { FILE *logits, *events; uint64_t frames; int failed; } dump_context;

static int read_exact(const char *path, uint8_t *output, size_t count)
{
    FILE *stream = fopen(path, "rb");
    int status;
    if (!stream) return -1;
    status = fread(output, 1u, count, stream) == count && fgetc(stream) == EOF && !ferror(stream) ? 0 : -1;
    if (fclose(stream) != 0) status = -1;
    return status;
}

static void on_frame(void *user, uint64_t epoch, const float logits[4], uint64_t frame, uint64_t clock,
                     const en_v7_ctc_scored_event *event)
{
    dump_context *context = (dump_context *)user;
    if (context->failed) return;
    if (epoch != 0u || event->available_after_sample != clock || fwrite(logits, sizeof(float), 4u, context->logits) != 4u) {
        context->failed = 1;
        return;
    }
    if (event->detected && fprintf(context->events,
        "%" PRIu32 "\t%" PRIu64 "\t%" PRIu64 "\t%.17g\t%.17g\t%" PRIu32 "\t%" PRIu64 "\n",
        event->keyword_id, frame, clock, event->score, event->complete_margin,
        event->window_frames, event->window_first_frame_sample) < 0) context->failed = 1;
    ++context->frames;
}

int main(int argc, char **argv)
{
    uint8_t record[EN_V7_SCORED_BINDING_BYTES], bytes[2u * EN_V7_KWS_MAX_FEED];
    int16_t samples[EN_V7_KWS_MAX_FEED];
    uint8_t *pack = NULL;
    en_v7_kws_model *model = NULL;
    en_v7_capture_epoch *stream = NULL;
    en_v7_device_identity device;
    FILE *pcm = NULL;
    dump_context context = {0};
    uint64_t offset = 0u;
    int status = 1;
    if (argc != 10 || (strcmp(argv[7], "1") != 0 && strcmp(argv[7], "2") != 0)) {
        fprintf(stderr, "usage: %s BINDING PIN_SHA256 ACTIVE_FRONTEND_SHA256 ACTIVE_FIRMWARE_SHA256 "
                "PACK PCM16 ID LOGITS EVENTS\n", argv[0]);
        return 2;
    }
    device.keyword_id = (uint32_t)(argv[7][0] - '0');
    device.binding_sha256 = argv[2]; device.frontend_sha256 = argv[3]; device.firmware_sha256 = argv[4];
    pack = (uint8_t *)malloc(EN_V7_KWS_PACK_BYTES);
    model = (en_v7_kws_model *)calloc(1u, sizeof(*model));
    stream = (en_v7_capture_epoch *)calloc(1u, sizeof(*stream));
    if (!pack || !model || !stream || read_exact(argv[1], record, sizeof(record)) != 0 ||
        read_exact(argv[5], pack, EN_V7_KWS_PACK_BYTES) != 0 ||
        en_v7_scored_capture_device_start(stream, model, pack, EN_V7_KWS_PACK_BYTES,
                                         record, sizeof(record), &device, 0u) != EN_V7_KWS_OK) {
        fprintf(stderr, "scored frozen binding or model rejected\n");
        goto done;
    }
    pcm = fopen(argv[6], "rb");
    if (!pcm) goto done;
    context.logits = fopen(argv[8], "wbx");
    if (!context.logits) goto done;
    context.events = fopen(argv[9], "wbx");
    if (!context.events) goto done;
    for (;;) {
        size_t count = fread(bytes, 1u, sizeof(bytes), pcm), i;
        if (count == 0u) break;
        if ((count & 1u) != 0u) { fprintf(stderr, "odd PCM16 payload\n"); goto done; }
        for (i = 0u; i < count / 2u; ++i) {
            uint32_t value = (uint32_t)bytes[2u * i] | ((uint32_t)bytes[2u * i + 1u] << 8u);
            samples[i] = (int16_t)((value & 0x8000u) ? (int32_t)value - 65536 : (int32_t)value);
        }
        if (en_v7_capture_epoch_feed(stream, 0u, samples, count / 2u, offset, on_frame, &context) != EN_V7_KWS_OK ||
            context.failed) { fprintf(stderr, "scored stream failed\n"); goto done; }
        offset += count / 2u;
    }
    if (ferror(pcm) || context.frames == 0u || fflush(context.logits) != 0 || fflush(context.events) != 0)
        goto done;
    status = 0;
done:
    if (pcm && fclose(pcm) != 0) status = 1;
    if (context.logits && fclose(context.logits) != 0) status = 1;
    if (context.events && fclose(context.events) != 0) status = 1;
    free(pack); free(model); free(stream);
    return status;
}
