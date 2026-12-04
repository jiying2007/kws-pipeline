#ifndef ENGLISH_V7_CAPTURE_H
#define ENGLISH_V7_CAPTURE_H

#include "v7_device_binding.h"

/* Portable acquisition boundary. The BSP supplies PCM and one real monotonic
 * clock shared with its GPIO/loopback edge. No device driver, model, clock
 * simulation, or physical-origin assertion is provided here.
 *
 * Zero-initialize one capture per original acquisition. A terminal capture
 * cannot be restarted. Calls and callbacks are serialized by the owner.
 * Sinks append the exact bytes supplied and return the accepted byte count;
 * short writes are fatal and are never retried. Retain both original sinks
 * and the first error fields even when a journal cannot accept its last row.
 */
#define EN_V7_CAPTURE_ID_MAX 96u
#define EN_V7_CAPTURE_SAMPLE_RATE 16000u
#define EN_V7_CAPTURE_BLOCK_SCOPE "v7-pcm-runtime-callback-v1"

enum en_v7_capture_mode {
    EN_V7_CAPTURE_TRIAL = 1,
    EN_V7_CAPTURE_RESOURCE = 2
};
enum en_v7_capture_status {
    EN_V7_CAPTURE_OK = 0,
    EN_V7_CAPTURE_BAD_ARGUMENT = -200,
    EN_V7_CAPTURE_BAD_STATE = -201,
    EN_V7_CAPTURE_IO = -202,
    EN_V7_CAPTURE_CLOCK = -203,
    EN_V7_CAPTURE_DISCONTINUITY = -204,
    EN_V7_CAPTURE_RUNTIME = -205,
    EN_V7_CAPTURE_WINDOW = -206
};
enum en_v7_capture_alignment {
    EN_V7_CAPTURE_GPIO = 1,
    EN_V7_CAPTURE_LOOPBACK = 2
};

typedef int (*en_v7_capture_clock)(void *user, uint64_t *monotonic_ns);
typedef size_t (*en_v7_capture_write)(void *user, const void *bytes, size_t count);

typedef struct {
    en_v7_capture_clock clock;
    void *clock_user;
    en_v7_capture_write journal;
    void *journal_user;
    en_v7_capture_write pcm;
    void *pcm_user;
    const char *session_id;
    const char *clock_id;
} en_v7_capture_io;

typedef struct {
    uint32_t magic;
    uint32_t mode;
    uint32_t keyword_id;
    int status;              /* first capture error, never overwritten */
    int runtime_status;      /* original startup/feed return */
    int journal_write_failed;
    int complete;
    int has_clock;
    int has_source_end;
    int has_capture;
    uint64_t startup_ns, start_ns, last_clock_ns, source_end_ns;
    uint64_t capture_after_ns, last_callback_ns;
    uint64_t observed_bad_clock_ns;
    uint64_t next_sample, records, blocks, callbacks;
    size_t short_write_expected, short_write_returned;
    en_v7_kws_stream *stream;
    en_v7_capture_io io;
    char session_id[EN_V7_CAPTURE_ID_MAX + 1u];
    char clock_id[EN_V7_CAPTURE_ID_MAX + 1u];
    char case_id[EN_V7_CAPTURE_ID_MAX + 1u];
    /* Bounded scratch, owned by the caller with the capture, not a large stack. */
    int16_t pcm_chunk[EN_V7_KWS_HOP];
    uint8_t pcm_little_endian[2u * EN_V7_KWS_HOP];
    char line[1536];
} en_v7_capture;

int en_v7_capture_start(en_v7_capture *capture, uint32_t mode,
                       const char *case_id, const en_v7_capture_io *io,
                       en_v7_kws_stream *stream, en_v7_kws_model *model,
                       const void *pack, size_t pack_bytes,
                       const uint8_t *binding, size_t binding_bytes,
                       const en_v7_device_identity *device);

/* Actual post-AFE PCM only. A chunk is copied and its original little-endian
 * bytes appended before feeding that same copy to the unchanged runtime.
 * capture_first_ns/capture_after_ns are the BSP's actual continuous recording
 * interval on io.clock_id, not feed/processing timestamps. The sample count
 * must cover that interval; each interval continues the preceding one.
 * Nonzero loss/reset reports or a noncontiguous clock terminate acquisition;
 * this qualification collector never silently repairs a discontinuity.
 */
int en_v7_capture_feed(en_v7_capture *capture, const int16_t *pcm,
                      size_t count, uint64_t first_sample,
                      uint64_t capture_first_ns, uint64_t capture_after_ns,
                      uint64_t dropped_samples, uint32_t resets);

/* observed_ns is the actual GPIO/loopback edge timestamp on io.clock_id.
 * It may arrive later through an event queue. It must not be synthesized
 * from PCM/frame counters and cannot lie in the future of the same clock.
 */
int en_v7_capture_source_end(en_v7_capture *capture, uint64_t observed_ns,
                            uint32_t alignment);

/* No PCM padding or decoder reset. TRIAL requires actual recorded PCM to
 * cover [-100,+750] ms; idle time before finish cannot extend that coverage.
 * RESOURCE records a continuous stream without an edge.
 */
int en_v7_capture_finish(en_v7_capture *capture);

/* Explicit owner cancellation retains a terminal failure; it is not a reset. */
int en_v7_capture_abort(en_v7_capture *capture);

#endif
