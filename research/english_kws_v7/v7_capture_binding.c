#include "v7_capture_binding.h"
#include "v7_capture_epoch_internal.h"

int en_v7_scored_capture_device_start(
    en_v7_capture_epoch *capture, en_v7_kws_model *model,
    const void *pack, size_t pack_bytes, const uint8_t *record,
    size_t record_bytes, const en_v7_device_identity *device, uint64_t epoch)
{
    int status;
    if (!capture) return EN_V7_KWS_BAD_ARGUMENT;
    capture->state = CAPTURE_INACTIVE;
    status = en_v7_scored_device_start(&capture->stream, model, pack, pack_bytes,
                                      record, record_bytes, device);
    if (status == EN_V7_KWS_OK) {
        capture->epoch = epoch;
        capture->state = CAPTURE_READY;
    }
    return status;
}
