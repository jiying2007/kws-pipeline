#ifndef ENGLISH_V7_CAPTURE_EPOCH_H
#define ENGLISH_V7_CAPTURE_EPOCH_H

#include "v7_kws_scored.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional scored research-capture adapter, not an ALSA or product layer.
 * Exactly one caller owns the state; this is not a concurrent API. During
 * a callback, feed/gap/restart on this capture return BAD_STATE. Callers
 * must not reinitialize or alter capture storage from a callback.
 * A capture epoch is caller-issued and strictly increases on source reopen
 * or unknown loss. Sample indices are relative to that epoch, not wall time.
 */
typedef struct {
    en_v7_kws_scored_stream stream;
    uint64_t epoch;
    unsigned state;
} en_v7_capture_epoch;

/* The frame index restarts at zero after every gap (within an epoch) and
 * on epoch restart. For unique evidence use (epoch, available_after_sample),
 * not the segment-local frame index. Neither is the true acoustic word end.
 */
typedef void (*en_v7_capture_epoch_callback)(
    void *user, uint64_t epoch, const float logits[4], uint64_t frame_index,
    uint64_t available_after_sample, const en_v7_ctc_scored_event *event);

int en_v7_capture_epoch_init(en_v7_capture_epoch *capture, const en_v7_kws_model *model,
                             const en_v7_ctc_scored_parameters *parameters, uint64_t epoch);

/* Known positive loss: stay in the same epoch and supply the trusted first
 * real sample index after the loss. A trusted positive gap can also be
 * declared before the first feed (e.g. known loss from the epoch origin).
 * Never fill missing audio with zeros.
 */
int en_v7_capture_epoch_gap(en_v7_capture_epoch *capture, uint64_t epoch,
                            uint64_t next_sample);

/* Reopen, same-index boundary or unknown loss: drop buffered input and
 * reset inference history. Next feed is at local sample 0 in the new
 * epoch unless a trusted positive gap was declared first. Both boundary
 * operations drop decoder cooldown; cross-
 * epoch app-level duplicate policy and timing are outside this adapter.
 */
int en_v7_capture_epoch_restart(en_v7_capture_epoch *capture, uint64_t new_epoch);

/* Stale or merely future epochs are rejected: restart is always explicit.
 * The non-null callback receives an evidence clock in the feed epoch (no padding).
 * Callback arguments referencing stream data are only valid during the call.
 * Delivery is nontransactional: callbacks for complete earlier frames may
 * precede a fatal error returned for the same block. On a fatal native error
 * the adapter becomes inactive, not retryable. Retire the failed epoch and
 * reinitialize with a globally fresh caller-issued epoch; init alone cannot
 * fence stale packets if the caller reuses an epoch ID.
 */
int en_v7_capture_epoch_feed(en_v7_capture_epoch *capture, uint64_t epoch,
                             const int16_t *pcm, size_t count, uint64_t first_sample,
                             en_v7_capture_epoch_callback callback, void *user);

#ifdef __cplusplus
}
#endif

#endif
