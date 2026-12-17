#include "v7_capture_epoch.h"

enum { CAPTURE_INACTIVE, CAPTURE_READY, CAPTURE_FEEDING };

typedef struct {
    uint64_t epoch;
    en_v7_capture_epoch_callback callback;
    void *user;
} capture_callback;

static void on_frame(void *user, const float logits[4], uint64_t frame,
                     uint64_t clock, const en_v7_ctc_scored_event *event)
{
    capture_callback *bridge = user;
    bridge->callback(bridge->user, bridge->epoch, logits, frame, clock, event);
}

static int checked_status(en_v7_capture_epoch *capture, int status)
{
    if (status != EN_V7_KWS_OK && status != EN_V7_KWS_BAD_CLOCK &&
        status != EN_V7_KWS_BAD_ARGUMENT)
        capture->state = CAPTURE_INACTIVE;
    return status;
}

int en_v7_capture_epoch_init(en_v7_capture_epoch *capture, const en_v7_kws_model *model,
                             const en_v7_ctc_scored_parameters *parameters, uint64_t epoch)
{
    int status;
    if (!capture) return EN_V7_KWS_BAD_ARGUMENT;
    capture->state = CAPTURE_INACTIVE;
    status = en_v7_kws_scored_init(&capture->stream, model, parameters);
    if (status == EN_V7_KWS_OK) {
        capture->epoch = epoch;
        capture->state = CAPTURE_READY;
    }
    return status;
}

int en_v7_capture_epoch_gap(en_v7_capture_epoch *capture, uint64_t epoch,
                            uint64_t next_sample)
{
    if (!capture || capture->state != CAPTURE_READY) return EN_V7_KWS_BAD_STATE;
    if (epoch != capture->epoch) return EN_V7_KWS_BAD_CLOCK;
    return checked_status(capture, en_v7_kws_scored_discontinuity(&capture->stream, next_sample));
}

int en_v7_capture_epoch_restart(en_v7_capture_epoch *capture, uint64_t new_epoch)
{
    int status;
    if (!capture || capture->state != CAPTURE_READY) return EN_V7_KWS_BAD_STATE;
    if (new_epoch <= capture->epoch) return EN_V7_KWS_BAD_CLOCK;
    status = checked_status(capture, en_v7_kws_scored_reset(&capture->stream));
    if (status == EN_V7_KWS_OK) capture->epoch = new_epoch;
    return status;
}

int en_v7_capture_epoch_feed(en_v7_capture_epoch *capture, uint64_t epoch,
                             const int16_t *pcm, size_t count, uint64_t first_sample,
                             en_v7_capture_epoch_callback callback, void *user)
{
    capture_callback bridge = { epoch, callback, user };
    int status;
    if (!capture || capture->state != CAPTURE_READY) return EN_V7_KWS_BAD_STATE;
    if (epoch != capture->epoch) return EN_V7_KWS_BAD_CLOCK;
    if (!callback) return EN_V7_KWS_BAD_ARGUMENT;
    capture->state = CAPTURE_FEEDING;
    status = en_v7_kws_scored_feed(&capture->stream, pcm, count, first_sample, on_frame, &bridge);
    capture->state = CAPTURE_READY;
    return checked_status(capture, status);
}
