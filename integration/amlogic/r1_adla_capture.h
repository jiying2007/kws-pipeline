#ifndef R1_ADLA_CAPTURE_H
#define R1_ADLA_CAPTURE_H

#include "r1_adla_stream.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { R1_ADLA_CAPTURE_STALE = 1, R1_ADLA_CAPTURE_PCM_S16LE = 1 };

typedef struct {
    uint64_t sequence;
    uint64_t capture_ms;
    uint32_t sample_rate;
    uint32_t channels;
    uint32_t format;
} r1_adla_capture_meta;

/* State belongs to the same serialized PCM owner as the stream. */
typedef struct {
    r1_adla_stream *stream;
    uint64_t next_sample;
    uint64_t sequence;
    uint64_t capture_ms;
    uint32_t last_samples;
    int failed;
} r1_adla_capture;

typedef struct {
    uint64_t segment;
    uint64_t segment_origin;
    uint64_t first_sample;
    uint64_t end_sample;
} r1_adla_capture_span;

typedef struct {
    uint32_t first_cut_sample;
    uint32_t cut_interval_samples;
} r1_adla_capture_schedule;

/* Start or re-arm after a source restart. The caller retains stream ownership. */
int r1_adla_capture_start(r1_adla_capture *capture, r1_adla_stream *stream, uint64_t origin);

/* Submit the original capture timestamp rather than the SHM publication timestamp.
 * Event samples refer to received PCM. A discontinuity starts a new segment at
 * the current sample cursor without inventing missing samples.
 * A duplicate or reordered sequence is ignored with R1_ADLA_CAPTURE_STALE. */
int r1_adla_capture_push(r1_adla_capture *capture, const r1_adla_capture_meta *meta,
                         const void *pcm, size_t bytes);

/* Report the half-open PCM span only after a complete successful feed.
 * The auxiliary worker can copy that PCM and span before returning the input
 * buffer. Any segment change invalidates its older outstanding reviews. */
int r1_adla_capture_push_with_span(r1_adla_capture *capture, const r1_adla_capture_meta *meta,
                                   const void *pcm, size_t bytes, r1_adla_capture_span *span);

/* Feed at the specified segment-relative cuts while committing the original
 * capture sequence, timestamp and span once. A supplied schedule must have a
 * nonzero interval. NULL feeds the original payload in one call.
 * Any partial feed failure leaves capture failed until r1_adla_capture_start. */
int r1_adla_capture_push_scheduled(r1_adla_capture *capture, const r1_adla_capture_meta *meta,
                                   const void *pcm, size_t bytes,
                                   const r1_adla_capture_schedule *schedule, r1_adla_capture_span *span);

#ifdef __cplusplus
}
#endif
#endif
