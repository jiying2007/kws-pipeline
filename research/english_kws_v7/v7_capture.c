#include "v7_capture.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define CAPTURE_MAGIC 0x56374350u
#define BEFORE_NS UINT64_C(100000000)
#define AFTER_NS UINT64_C(750000000)

static int identifier(const char *value)
{
    size_t count = 0u;
    if (!value || !value[0]) return 0;
    while (value[count]) {
        unsigned char c = (unsigned char)value[count];
        if (count == EN_V7_CAPTURE_ID_MAX ||
            !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == ':'))
            return 0;
        ++count;
    }
    return 1;
}

static int emit(en_v7_capture *c, const char *format, ...)
{
    int length;
    size_t written;
    va_list args;
    if (c->journal_write_failed) return c->status;
    va_start(args, format);
    length = vsnprintf(c->line, sizeof c->line, format, args);
    va_end(args);
    if (length < 0 || (size_t)length >= sizeof c->line) {
        if (!c->status) c->status = EN_V7_CAPTURE_BAD_ARGUMENT;
        return c->status;
    }
    written = c->io.journal(c->io.journal_user, c->line, (size_t)length);
    if (written != (size_t)length) {
        c->journal_write_failed = 1;
        c->short_write_expected = (size_t)length;
        c->short_write_returned = written;
        if (!c->status) c->status = EN_V7_CAPTURE_IO;
        return c->status;
    }
    ++c->records;
    return EN_V7_CAPTURE_OK;
}

static int fail(en_v7_capture *c, int status, const char *reason)
{
    if (!c->status) {
        c->status = status;
        (void)emit(c,
            "{\"kind\":\"failure\",\"record_index\":%" PRIu64
            ",\"at_ns\":%" PRIu64 ",\"status\":%d,\"runtime_status\":%d,"
            "\"reason\":\"%s\",\"samples\":%" PRIu64
            ",\"observed_bad_clock_ns\":%" PRIu64
            ",\"short_write_expected\":%zu,\"short_write_returned\":%zu}\n",
            c->records, c->last_clock_ns, c->status, c->runtime_status, reason,
            c->next_sample, c->observed_bad_clock_ns,
            c->short_write_expected, c->short_write_returned);
    }
    return c->status;
}

static int clock_now(en_v7_capture *c, uint64_t *value)
{
    uint64_t now = 0u;
    if (c->io.clock(c->io.clock_user, &now) != 0) {
        c->observed_bad_clock_ns = now;
        return fail(c, EN_V7_CAPTURE_CLOCK, "clock_read_failed");
    }
    if (c->has_clock && now < c->last_clock_ns) {
        c->observed_bad_clock_ns = now;
        return fail(c, EN_V7_CAPTURE_CLOCK, "clock_regressed");
    }
    c->last_clock_ns = now;
    c->has_clock = 1;
    *value = now;
    return EN_V7_CAPTURE_OK;
}

static int active(en_v7_capture *c)
{
    if (!c || c->magic != CAPTURE_MAGIC) return EN_V7_CAPTURE_BAD_STATE;
    if (c->status) return c->status;
    if (c->complete) return EN_V7_CAPTURE_BAD_STATE;
    return EN_V7_CAPTURE_OK;
}

static void frame(void *user, const float logits[4], uint64_t frame_index,
                  uint64_t available_after_sample, const en_v7_ctc_event *event)
{
    en_v7_capture *c = user;
    uint64_t now;
    (void)logits;
    if (c->status || !event->detected) return;
    if (event->detected != 1u || event->keyword_id != c->keyword_id ||
        event->available_after_sample != available_after_sample ||
        frame_index > (UINT64_MAX - EN_V7_KWS_FFT) / EN_V7_KWS_HOP ||
        available_after_sample != EN_V7_KWS_FFT + EN_V7_KWS_HOP * frame_index) {
        (void)emit(c,
            "{\"kind\":\"rejected_callback\",\"record_index\":%" PRIu64
            ",\"at_ns\":%" PRIu64 ",\"detected\":%" PRIu32 ",\"keyword_id\":%" PRIu32
            ",\"frame\":%" PRIu64 ",\"available_after_sample\":%" PRIu64
            ",\"event_available_after_sample\":%" PRIu64 "}\n",
            c->records, c->last_clock_ns, event->detected, event->keyword_id,
            frame_index, available_after_sample, event->available_after_sample);
        (void)fail(c, EN_V7_CAPTURE_RUNTIME, "runtime_callback_identity");
        return;
    }
    if (clock_now(c, &now) != EN_V7_CAPTURE_OK) return;
    if (emit(c,
        "{\"kind\":\"callback\",\"record_index\":%" PRIu64
        ",\"at_ns\":%" PRIu64 ",\"callback_ns\":%" PRIu64
        ",\"clock_id\":\"%s\",\"sequence\":%" PRIu64
        ",\"keyword_id\":%" PRIu32 ",\"frame\":%" PRIu64
        ",\"available_after_sample\":%" PRIu64 "}\n",
        c->records, now, now, c->clock_id, c->callbacks, event->keyword_id,
        frame_index, available_after_sample) == EN_V7_CAPTURE_OK)
    {
        ++c->callbacks;
        c->last_callback_ns = now;
    }
}

int en_v7_capture_start(en_v7_capture *c, uint32_t mode,
                       const char *case_id, const en_v7_capture_io *io,
                       en_v7_kws_stream *stream, en_v7_kws_model *model,
                       const void *pack, size_t pack_bytes,
                       const uint8_t *binding, size_t binding_bytes,
                       const en_v7_device_identity *device)
{
    uint64_t now;
    char pack_sha[65];
    if (!c) return EN_V7_CAPTURE_BAD_ARGUMENT;
    if (c->magic != 0u) return EN_V7_CAPTURE_BAD_STATE;
    if (!io || !io->clock || !io->journal || !io->pcm ||
        !identifier(io->session_id) || !identifier(io->clock_id) ||
        (mode != EN_V7_CAPTURE_TRIAL && mode != EN_V7_CAPTURE_RESOURCE) ||
        (mode == EN_V7_CAPTURE_TRIAL ? !identifier(case_id) : case_id != NULL)) {
        memset(c, 0, sizeof *c);
        c->magic = CAPTURE_MAGIC;
        c->status = EN_V7_CAPTURE_BAD_ARGUMENT;
        return EN_V7_CAPTURE_BAD_ARGUMENT;
    }
    memset(c, 0, sizeof *c);
    c->magic = CAPTURE_MAGIC;
    c->mode = mode;
    c->io = *io;
    c->stream = stream;
    strcpy(c->session_id, io->session_id);
    strcpy(c->clock_id, io->clock_id);
    if (case_id) strcpy(c->case_id, case_id);
    if (clock_now(c, &now) != EN_V7_CAPTURE_OK) return c->status;
    c->startup_ns = now;
    /* Preserve the actual original runtime return before qualification. */
    c->runtime_status = en_v7_device_start(stream, model, pack, pack_bytes,
                                         binding, binding_bytes, device);
    if (c->runtime_status != EN_V7_KWS_OK) {
        (void)emit(c,
            "{\"schema\":\"ssc305-v7-portable-capture-v1\",\"kind\":\"startup\","
            "\"record_index\":%" PRIu64 ",\"at_ns\":%" PRIu64
            ",\"session_id\":\"%s\",\"clock_id\":\"%s\",\"case_id\":\"%s\","
            "\"mode\":\"%s\",\"runtime_status\":%d}\n",
            c->records, now, c->session_id, c->clock_id, c->case_id,
            mode == EN_V7_CAPTURE_TRIAL ? "trial" : "resource", c->runtime_status);
        return fail(c, EN_V7_CAPTURE_RUNTIME, "runtime_startup_failed");
    }
    c->keyword_id = device->keyword_id;
    memcpy(pack_sha, binding + 28u, 64u);
    pack_sha[64] = '\0';
    return emit(c,
        "{\"schema\":\"ssc305-v7-portable-capture-v1\",\"kind\":\"startup\","
        "\"record_index\":%" PRIu64 ",\"at_ns\":%" PRIu64
        ",\"session_id\":\"%s\",\"clock_id\":\"%s\",\"case_id\":\"%s\","
        "\"mode\":\"%s\",\"runtime_status\":%d,\"keyword_id\":%" PRIu32
        ",\"sample_rate_hz\":16000,\"block_measurement_scope\":\"" EN_V7_CAPTURE_BLOCK_SCOPE "\","
        "\"loaded_pack_sha256\":\"%s\","
        "\"loaded_binding_sha256\":\"%s\",\"frontend_sha256\":\"%s\","
        "\"firmware_sha256\":\"%s\"}\n",
        c->records, now, c->session_id, c->clock_id, c->case_id,
        mode == EN_V7_CAPTURE_TRIAL ? "trial" : "resource", c->runtime_status,
        c->keyword_id, pack_sha, device->binding_sha256,
        device->frontend_sha256, device->firmware_sha256);
}

int en_v7_capture_feed(en_v7_capture *c, const int16_t *pcm,
                      size_t count, uint64_t first_sample,
                      uint64_t capture_first_ns, uint64_t capture_after_ns,
                      uint64_t dropped_samples, uint32_t resets)
{
    uint64_t began, ended;
    size_t offset = 0u;
    int status = active(c);
    if (status != EN_V7_CAPTURE_OK) return status;
    if (!pcm || !count || count > EN_V7_KWS_MAX_FEED ||
        (uint64_t)count > UINT64_MAX - c->next_sample)
        return fail(c, EN_V7_CAPTURE_BAD_ARGUMENT, "invalid_pcm_block");
    if (first_sample != c->next_sample || dropped_samples || resets ||
        (c->has_capture && capture_first_ns != c->capture_after_ns)) {
        (void)emit(c,
            "{\"kind\":\"discontinuity\",\"record_index\":%" PRIu64
            ",\"at_ns\":%" PRIu64 ",\"expected_sample\":%" PRIu64
            ",\"observed_sample\":%" PRIu64 ",\"dropped_samples\":%" PRIu64
            ",\"resets\":%" PRIu32 ",\"expected_capture_first_ns\":%" PRIu64
            ",\"capture_first_ns\":%" PRIu64 ",\"capture_after_ns\":%" PRIu64 "}\n",
            c->records, c->last_clock_ns, c->next_sample, first_sample, dropped_samples, resets,
            c->capture_after_ns, capture_first_ns, capture_after_ns);
        return fail(c, EN_V7_CAPTURE_DISCONTINUITY, "explicit_discontinuity");
    }
    if (clock_now(c, &began) != EN_V7_CAPTURE_OK) return c->status;
    if (capture_first_ns >= capture_after_ns || capture_after_ns > began ||
        capture_first_ns < c->startup_ns ||
        capture_after_ns - capture_first_ns > (uint64_t)count * UINT64_C(62500)) {
        (void)emit(c,
            "{\"kind\":\"rejected_capture_interval\",\"record_index\":%" PRIu64
            ",\"at_ns\":%" PRIu64 ",\"capture_first_ns\":%" PRIu64
            ",\"capture_after_ns\":%" PRIu64 ",\"samples\":%zu}\n",
            c->records, began, capture_first_ns, capture_after_ns, count);
        return fail(c, EN_V7_CAPTURE_CLOCK, "actual_capture_interval");
    }
    if (!c->has_capture) c->start_ns = capture_first_ns;
    while (offset < count) {
        size_t chunk = count - offset;
        size_t written;
        if (chunk > EN_V7_KWS_HOP) chunk = EN_V7_KWS_HOP;
        /* At most one frame per runtime call. A callback failure stops before
         * any subsequent frame, without changing the runtime or its math. */
        for (size_t i = 0u; i < chunk; ++i) {
            uint16_t value;
            c->pcm_chunk[i] = pcm[offset + i];
            value = (uint16_t)c->pcm_chunk[i];
            c->pcm_little_endian[2u * i] = (uint8_t)value;
            c->pcm_little_endian[2u * i + 1u] = (uint8_t)(value >> 8u);
        }
        written = c->io.pcm(c->io.pcm_user, c->pcm_little_endian, 2u * chunk);
        if (written != 2u * chunk) {
            c->short_write_expected = 2u * chunk;
            c->short_write_returned = written;
            return fail(c, EN_V7_CAPTURE_IO, "pcm_short_write");
        }
        c->runtime_status = en_v7_kws_feed(c->stream, c->pcm_chunk, chunk,
                                          c->next_sample, frame, c);
        if (c->runtime_status != EN_V7_KWS_OK)
            return fail(c, EN_V7_CAPTURE_RUNTIME, "runtime_feed_failed");
        c->next_sample += chunk;
        offset += chunk;
        if (c->status) return c->status;
    }
    if (clock_now(c, &ended) != EN_V7_CAPTURE_OK) return c->status;
    c->capture_after_ns = capture_after_ns;
    c->has_capture = 1;
    if (emit(c,
        "{\"kind\":\"block\",\"record_index\":%" PRIu64
        ",\"at_ns\":%" PRIu64 ",\"begin_ns\":%" PRIu64
        ",\"session_id\":\"%s\",\"sequence\":%" PRIu64
        ",\"first_sample\":%" PRIu64 ",\"samples\":%zu,\"processing_ns\":%" PRIu64
        ",\"capture_first_ns\":%" PRIu64 ",\"capture_after_ns\":%" PRIu64
        ",\"dropped_samples\":0,\"resets\":0}\n",
        c->records, ended, began, c->session_id, c->blocks,
        first_sample, count, ended - began, capture_first_ns, capture_after_ns) != EN_V7_CAPTURE_OK)
        return c->status;
    ++c->blocks;
    return EN_V7_CAPTURE_OK;
}

int en_v7_capture_source_end(en_v7_capture *c, uint64_t observed_ns,
                            uint32_t alignment)
{
    uint64_t now;
    int status = active(c);
    if (status != EN_V7_CAPTURE_OK) return status;
    if (c->mode != EN_V7_CAPTURE_TRIAL || c->has_source_end || !c->has_capture ||
        (alignment != EN_V7_CAPTURE_GPIO && alignment != EN_V7_CAPTURE_LOOPBACK))
        return fail(c, EN_V7_CAPTURE_BAD_ARGUMENT, "source_edge_identity");
    if (clock_now(c, &now) != EN_V7_CAPTURE_OK) return c->status;
    if (observed_ns < c->start_ns || observed_ns > now ||
        observed_ns - c->start_ns < BEFORE_NS || observed_ns > UINT64_MAX - AFTER_NS) {
        (void)emit(c,
            "{\"kind\":\"rejected_source_end\",\"record_index\":%" PRIu64
            ",\"at_ns\":%" PRIu64 ",\"source_end_ns\":%" PRIu64 "}\n",
            c->records, now, observed_ns);
        return fail(c, EN_V7_CAPTURE_WINDOW, "source_edge_time");
    }
    c->source_end_ns = observed_ns;
    c->has_source_end = 1;
    return emit(c,
        "{\"kind\":\"source_end\",\"record_index\":%" PRIu64
        ",\"at_ns\":%" PRIu64 ",\"source_end_ns\":%" PRIu64
        ",\"clock_id\":\"%s\",\"alignment\":\"%s\"}\n",
        c->records, now, observed_ns, c->clock_id,
        alignment == EN_V7_CAPTURE_GPIO ? "gpio" : "loopback");
}

int en_v7_capture_finish(en_v7_capture *c)
{
    uint64_t now;
    int status = active(c);
    if (status != EN_V7_CAPTURE_OK) return status;
    if (clock_now(c, &now) != EN_V7_CAPTURE_OK) return c->status;
    if (!c->blocks || !c->next_sample)
        return fail(c, EN_V7_CAPTURE_BAD_STATE, "empty_capture");
    if (c->mode == EN_V7_CAPTURE_TRIAL &&
        (!c->has_source_end || c->capture_after_ns < c->source_end_ns + AFTER_NS ||
         c->last_callback_ns > c->capture_after_ns))
        return fail(c, EN_V7_CAPTURE_WINDOW, "incomplete_observation_window");
    if (emit(c,
        "{\"kind\":\"complete\",\"record_index\":%" PRIu64
        ",\"at_ns\":%" PRIu64 ",\"samples\":%" PRIu64
        ",\"blocks\":%" PRIu64 ",\"callbacks\":%" PRIu64
        ",\"capture_start_ns\":%" PRIu64 ",\"capture_after_ns\":%" PRIu64
        ",\"runtime_status\":%d}\n",
        c->records, now, c->next_sample, c->blocks, c->callbacks, c->start_ns, c->capture_after_ns,
        c->runtime_status) != EN_V7_CAPTURE_OK) return c->status;
    c->complete = 1;
    return EN_V7_CAPTURE_OK;
}

int en_v7_capture_abort(en_v7_capture *c)
{
    int status = active(c);
    if (status != EN_V7_CAPTURE_OK) return status;
    return fail(c, EN_V7_CAPTURE_BAD_STATE, "owner_cancelled");
}
