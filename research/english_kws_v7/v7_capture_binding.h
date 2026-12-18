#ifndef ENGLISH_V7_CAPTURE_BINDING_H
#define ENGLISH_V7_CAPTURE_BINDING_H

#include "v7_capture_epoch.h"
#include "v7_device_binding_scored.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Verify the frozen binding, active identities and packed weights before
 * accepting PCM. A failed start leaves the capture inactive, even when it
 * was previously started. Use caller-owned writable storage, a model that
 * is not shared with another active stream, and a fresh caller-issued
 * epoch on each successful start. Do not call from a feed callback.
 *
 * This endpoint does not read a microphone or infer capture timestamps. */
int en_v7_scored_capture_device_start(
    en_v7_capture_epoch *capture, en_v7_kws_model *model,
    const void *pack, size_t pack_bytes, const uint8_t *record,
    size_t record_bytes, const en_v7_device_identity *device, uint64_t epoch);

#ifdef __cplusplus
}
#endif

#endif
