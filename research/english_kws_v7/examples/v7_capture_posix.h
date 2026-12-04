#ifndef ENGLISH_V7_CAPTURE_POSIX_EXAMPLE_H
#define ENGLISH_V7_CAPTURE_POSIX_EXAMPLE_H

#include "v7_capture.h"
#include <stdio.h>

/* Example for a POSIX BSP application. This is not an MI_AI/ALSA driver and
 * has not been compiled or run with an actual SSC305 SDK. The owner delivers
 * its real post-AFE buffers and synchronized GPIO/loopback timestamps.
 * It must also retain the original dual-mic/AFE WAVs and observed case data.
 */
typedef struct {
    en_v7_capture capture;
    FILE *journal, *pcm, *outcome;
    char journal_path[4096], pcm_path[4096], outcome_path[4096];
    char loaded_pack_sha256[65], loaded_binding_sha256[65];
    int finalized, terminal_reported;
} en_v7_posix_capture;

int en_v7_posix_open(en_v7_posix_capture *example, const char *fresh_directory,
                    uint32_t mode, const char *case_id,
                    const char *session_id, const char *clock_id,
                    en_v7_kws_stream *stream, en_v7_kws_model *model,
                    const void *pack, size_t pack_bytes,
                    const uint8_t *binding, size_t binding_bytes,
                    const en_v7_device_identity *device);
int en_v7_posix_afe_block(en_v7_posix_capture *example, const int16_t *pcm,
                        size_t count, uint64_t first_sample,
                        uint64_t capture_first_ns, uint64_t capture_after_ns,
                        uint64_t dropped_samples, uint32_t resets);
int en_v7_posix_source_end(en_v7_posix_capture *example,
                         uint64_t actual_edge_ns, uint32_t alignment);
int en_v7_posix_finish(en_v7_posix_capture *example);
int en_v7_posix_abort(en_v7_posix_capture *example);

/* Call only after the final API has returned. stdout is a dedicated channel
 * captured by a separate process owner. Preserve returned_status verbatim;
 * exit nonzero if either the capture return or this report return is nonzero.
 * The original outcome is never rewritten, even if its final close failed.
 */
int en_v7_posix_report_final_return(en_v7_posix_capture *example,
                                  int returned_status, FILE *channel);

#endif
