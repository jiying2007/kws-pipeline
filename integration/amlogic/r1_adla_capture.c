#include "r1_adla_capture.h"

enum { SAMPLE_RATE = 16000, SAMPLES_PER_MS = 16, TIMESTAMP_TOLERANCE_MS = 4 };

int r1_adla_capture_start(r1_adla_capture *capture, r1_adla_stream *stream, uint64_t origin)
{
    if (!capture || !stream) {
        return FSMN_BAD_ARGUMENT;
    }
    const int result = r1_adla_reset(stream, origin);
    if (result == FSMN_OK) {
        *capture = (r1_adla_capture){.stream = stream, .next_sample = origin};
    }
    return result;
}

static int discontinuity(const r1_adla_capture *capture, const r1_adla_capture_meta *meta)
{
    if (meta->sequence - capture->sequence != 1 || meta->capture_ms < capture->capture_ms) {
        return 1;
    }
    const uint64_t elapsed = meta->capture_ms - capture->capture_ms;
    const uint32_t expected = capture->last_samples / SAMPLES_PER_MS;
    return elapsed > expected + TIMESTAMP_TOLERANCE_MS ||
           elapsed + TIMESTAMP_TOLERANCE_MS < expected;
}

static int feed_at_cuts(r1_adla_capture *capture, const unsigned char *pcm, size_t bytes,
                        const r1_adla_capture_schedule *schedule)
{
    uint64_t relative_sample = 0;
    if (schedule) {
        r1_adla_pcm_clock clock;
        const int result = r1_adla_get_pcm_clock(capture->stream, &clock);
        if (result != FSMN_OK)
            return result;
        if (clock.next_sample != capture->next_sample || clock.origin > clock.next_sample)
            return FSMN_BAD_STATE;
        relative_sample = clock.next_sample - clock.origin;
    }

    for (size_t offset = 0; offset < bytes;) {
        size_t chunk = bytes - offset;
        if (schedule) {
            const uint64_t first = schedule->first_cut_sample;
            const uint64_t interval = schedule->cut_interval_samples;
            const uint64_t until_cut = relative_sample < first ? first - relative_sample :
                interval - (relative_sample - first) % interval;
            if (until_cut < chunk / 2)
                chunk = (size_t)until_cut * 2;
        }
        size_t consumed = 0;
        const int result = r1_adla_feed(capture->stream, pcm + offset, chunk, &consumed);
        if (result != FSMN_OK || consumed != chunk)
            return result != FSMN_OK ? result : FSMN_BACKEND_ERROR;
        offset += chunk;
        relative_sample += chunk / 2;
    }
    return FSMN_OK;
}

int r1_adla_capture_push_scheduled(r1_adla_capture *capture, const r1_adla_capture_meta *meta,
                                   const void *pcm, size_t bytes,
                                   const r1_adla_capture_schedule *schedule, r1_adla_capture_span *span)
{
    if (!capture || !meta || !pcm || !bytes || bytes % 2 || bytes > FSMN_MAX_INPUT_BYTES ||
        meta->sample_rate != SAMPLE_RATE || meta->channels != 1 ||
        meta->format != R1_ADLA_CAPTURE_PCM_S16LE || (schedule && !schedule->cut_interval_samples)) {
        return FSMN_BAD_ARGUMENT;
    }
    if (!capture->stream || capture->failed) {
        return FSMN_BAD_STATE;
    }
    if (capture->last_samples && meta->sequence <= capture->sequence) {
        return R1_ADLA_CAPTURE_STALE;
    }
    const uint32_t samples = (uint32_t)(bytes / 2);
    if (samples > UINT64_MAX - capture->next_sample) {
        return FSMN_RANGE_ERROR;
    }
    if (capture->last_samples && discontinuity(capture, meta)) {
        const int result = r1_adla_notify_gap(capture->stream, capture->next_sample);
        if (result != FSMN_OK) {
            capture->failed = 1;
            return result;
        }
    }
    const int result = feed_at_cuts(capture, pcm, bytes, schedule);
    if (result != FSMN_OK) {
        capture->failed = 1;
        return result;
    }
    if (span) {
        r1_adla_pcm_clock clock;
        const int clock_result = r1_adla_get_pcm_clock(capture->stream, &clock);
        if (clock_result != FSMN_OK || clock.next_sample != capture->next_sample + samples) {
            capture->failed = 1;
            return clock_result != FSMN_OK ? clock_result : FSMN_BAD_STATE;
        }
        *span = (r1_adla_capture_span){clock.segment, clock.origin,
                                        capture->next_sample, clock.next_sample};
    }
    capture->next_sample += samples;
    capture->sequence = meta->sequence;
    capture->capture_ms = meta->capture_ms;
    capture->last_samples = samples;
    return FSMN_OK;
}

int r1_adla_capture_push_with_span(r1_adla_capture *capture, const r1_adla_capture_meta *meta,
                                   const void *pcm, size_t bytes, r1_adla_capture_span *span)
{
    return r1_adla_capture_push_scheduled(capture, meta, pcm, bytes, NULL, span);
}

int r1_adla_capture_push(r1_adla_capture *capture, const r1_adla_capture_meta *meta,
                         const void *pcm, size_t bytes)
{
    return r1_adla_capture_push_with_span(capture, meta, pcm, bytes, NULL);
}
