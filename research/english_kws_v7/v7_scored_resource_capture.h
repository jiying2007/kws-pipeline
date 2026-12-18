#ifndef ENGLISH_V7_SCORED_RESOURCE_CAPTURE_H
#define ENGLISH_V7_SCORED_RESOURCE_CAPTURE_H

#include "v7_capture_binding.h"
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Optional Linux acquisition adapter. Not a microphone, pacing simulator or
 * product evidence by itself. The AFE producer snapshots CLOCK_MONOTONIC
 * at ownership transfer of each completed block, before any queue. */
typedef struct {
    uint64_t sequence, capture_epoch, first_sample;
    uint64_t ready_ns, processing_start_ns, processing_complete_ns;
    size_t samples;
    char loaded_binding_sha256[65];
} en_v7_scored_resource_row;

typedef struct {
    en_v7_capture_epoch capture;
    uint64_t next_sample, sequence, last_ready_ns, last_complete_ns;
    char loaded_binding_sha256[65];
    unsigned active, feeding, used_epoch;
} en_v7_scored_resource_capture;

/* Initialize capture storage to zero before first use; one serialized owner.
 * Do not reopen inside a measured session. Retire the entire session on
 * drops, XRUN, source reopen, rebind, journal overflow or partial I/O. Pass a
 * fresh caller-owned epoch on a later start. No restart/zero-fill fallback. */
int en_v7_scored_resource_start(en_v7_scored_resource_capture *ctx, en_v7_kws_model *model,
    const void *pack, size_t pack_bytes, const uint8_t *record, size_t record_bytes,
    const en_v7_device_identity *device, uint64_t epoch);

/* End a measured session; never allows reusing a previous epoch. */
int en_v7_scored_resource_retire(en_v7_scored_resource_capture *ctx);

/* Returns OK with actual kernel monotonic nanoseconds, never a sample clock. */
int en_v7_scored_resource_now(uint64_t *ns);

/* A successful row describes only one completed feed. A failed feed leaves the
 * caller's row unchanged and retires the session (callbacks are not rolled back).
 * This function performs no journal I/O. Use a bounded, loss-detecting queue or
 * RAM journal; a failed write or overflow invalidates the whole session. */
int en_v7_scored_resource_feed(en_v7_scored_resource_capture *ctx, uint64_t epoch,
    const int16_t *pcm, size_t count, uint64_t first_sample, uint64_t ready_ns,
    en_v7_capture_epoch_callback callback, void *user, en_v7_scored_resource_row *row);

/* The producer owns this state upstream of IPC/slot allocation. Zero-initialize
 * before the first session. Preserve the ticket unchanged across the queue.
 * For XRUN, rejection before commit, or unknown loss, set sticky loss even
 * when no later block arrives. The hardware owner still must fence lifecycle
 * operations and terminate capture on discontinuities. Not thread-safe. */
typedef struct {
    uint64_t epoch, blocks, frames;
    unsigned state, loss_seen;
} en_v7_scored_resource_producer;
typedef struct {
    uint64_t capture_epoch, first_sample, ready_ns;
    size_t samples;
} en_v7_scored_resource_ticket;

int en_v7_scored_resource_producer_begin(en_v7_scored_resource_producer *producer, uint64_t epoch);
int en_v7_scored_resource_producer_stamp(en_v7_scored_resource_producer *producer,
    size_t count, en_v7_scored_resource_ticket *ticket);
int en_v7_scored_resource_producer_loss(en_v7_scored_resource_producer *producer);

/* Call once at the producer after capture has stopped and all publish outcomes
 * are known. Retain the producer's exact seal and the separately flushed
 * consumer journal, including any failure. Never generate this at the consumer
 * from delivered rows. This flushes stdio; the caller must still check fclose
 * before hashing or publishing the seal. An I/O error invalidates the evidence
 * and must not be retried for the same epoch. This is not a durability sync. */
int en_v7_scored_resource_producer_seal(FILE *stream, en_v7_scored_resource_producer *producer,
    const char *session_id, const char *clock_id);

/* Out-of-band writer; IDs must be nonempty ASCII [a-zA-Z0-9_.:-].
 * Use KWS_SOAK_SESSION_ID and KWS_SOAK_CLOCK_ID from the Linux collector.
 * Check fflush/fclose as well. Writes only completed, continuous blocks. */
int en_v7_scored_resource_write(FILE *stream, const en_v7_scored_resource_row *row,
    const char *session_id, const char *clock_id);
#ifdef __cplusplus
}
#endif

#endif
