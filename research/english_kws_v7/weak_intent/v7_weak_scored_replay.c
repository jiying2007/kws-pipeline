/* Research-only direct scored API harness. No qualification binding is minted. */
#include "../v7_kws_scored.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    FILE *logits, *frames, *events;
    uint64_t count;
    int failed;
} context;

static int integer(const char *text, uint64_t *result)
{
    char *end;
    unsigned long long value;
    if (!text || !*text || *text == '-') return -1;
    errno = 0;
    value = strtoull(text, &end, 10);
    if (errno || *end) return -1;
    *result = (uint64_t)value;
    return 0;
}

static int number(const char *text, double *result)
{
    char *end;
    errno = 0;
    *result = strtod(text, &end);
    return errno || end == text || *end || !isfinite(*result) ? -1 : 0;
}

static void on_frame(void *user, const float logits[4], uint64_t frame,
                     uint64_t clock, const en_v7_ctc_scored_event *event)
{
    context *c = (context *)user;
    if (c->failed) return;
    if (event->available_after_sample != clock || fwrite(logits, sizeof(float), 4u, c->logits) != 4u ||
        fprintf(c->frames, "%" PRIu64 "\t%" PRIu64 "\t%" PRIu32 "\t%.17g\t%.17g\t%" PRIu32
                "\t%" PRIu64 "\t%" PRIu32 "\t%" PRIu32 "\n",
                frame, clock, event->score_available, event->score, event->complete_margin,
                event->window_frames, event->window_first_frame_sample, event->detected, event->keyword_id) < 0) {
        c->failed = 1;
        return;
    }
    if (event->detected && fprintf(c->events,
        "%" PRIu32 "\t%" PRIu64 "\t%" PRIu64 "\t%.17g\t%.17g\t%" PRIu32 "\t%" PRIu64 "\n",
        event->keyword_id, frame, clock, event->score, event->complete_margin,
        event->window_frames, event->window_first_frame_sample) < 0) c->failed = 1;
    ++c->count;
}

int main(int argc, char **argv)
{
    uint64_t id, low, high, cooldown;
    en_v7_ctc_scored_parameters parameters;
    en_v7_kws_model *model = NULL;
    en_v7_kws_scored_stream *stream = NULL;
    unsigned char *pack = NULL, bytes[2u * EN_V7_KWS_MAX_FEED];
    int16_t pcm[EN_V7_KWS_MAX_FEED];
    FILE *file = NULL, *audio = NULL;
    context c = {0};
    uint64_t offset = 0u;
    int status = 1;
    if (argc != 12 || integer(argv[3], &id) || (id != 1u && id != 2u) ||
        integer(argv[4], &low) || low > UINT32_MAX || integer(argv[5], &high) || high > UINT32_MAX ||
        integer(argv[6], &cooldown) || number(argv[7], &parameters.score_threshold) ||
        number(argv[8], &parameters.min_complete_margin)) {
        fprintf(stderr, "usage: %s PACK PCM ID MIN MAX COOLDOWN THRESHOLD MARGIN LOGITS FRAMES EVENTS\n", argv[0]);
        return 2;
    }
    parameters.min_window_frames = (uint32_t)low;
    parameters.max_window_frames = (uint32_t)high;
    parameters.cooldown_samples = cooldown;
    if (en_v7_ctc_scored_validate(&parameters) != EN_V7_CTC_OK) return 2;
    pack = (unsigned char *)malloc(EN_V7_KWS_PACK_BYTES);
    model = (en_v7_kws_model *)calloc(1u, sizeof(*model));
    stream = (en_v7_kws_scored_stream *)calloc(1u, sizeof(*stream));
    file = fopen(argv[1], "rb");
    if (!pack || !model || !stream || !file ||
        fread(pack, 1u, EN_V7_KWS_PACK_BYTES, file) != EN_V7_KWS_PACK_BYTES || fgetc(file) != EOF || ferror(file)) goto done;
    if (fclose(file) != 0) { file = NULL; goto done; }
    file = NULL;
    if (en_v7_kws_model_load(model, pack, EN_V7_KWS_PACK_BYTES, (uint32_t)id) != EN_V7_KWS_OK ||
        en_v7_kws_scored_init(stream, model, &parameters) != EN_V7_KWS_OK) goto done;
    audio = fopen(argv[2], "rb");
    c.logits = fopen(argv[9], "wbx");
    c.frames = fopen(argv[10], "wx");
    c.events = fopen(argv[11], "wx");
    if (!audio || !c.logits || !c.frames || !c.events) goto done;
    for (;;) {
        size_t count = fread(bytes, 1u, sizeof(bytes), audio), i;
        if (!count) break;
        if (count & 1u) goto done;
        for (i = 0u; i < count / 2u; ++i) {
            uint32_t v = (uint32_t)bytes[2u * i] | (uint32_t)bytes[2u * i + 1u] << 8u;
            pcm[i] = (int16_t)((v & 0x8000u) ? (int32_t)v - 65536 : (int32_t)v);
        }
        if (en_v7_kws_scored_feed(stream, pcm, count / 2u, offset, on_frame, &c) != EN_V7_KWS_OK || c.failed) goto done;
        offset += count / 2u;
    }
    if (ferror(audio) || !c.count || fflush(c.logits) || fflush(c.frames) || fflush(c.events)) goto done;
    status = 0;
done:
    if (file && fclose(file)) status = 1;
    if (audio && fclose(audio)) status = 1;
    if (c.logits && fclose(c.logits)) status = 1;
    if (c.frames && fclose(c.frames)) status = 1;
    if (c.events && fclose(c.events)) status = 1;
    free(pack); free(model); free(stream);
    if (status) fprintf(stderr, "weak research native replay failed\n");
    return status;
}
