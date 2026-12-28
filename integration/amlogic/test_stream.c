/* Explicit board contract test. Inputs are the retained two development clips. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "r1_adla_capture.h"
#include "r1_adla_stream.h"

typedef struct {
    r1_adla_stream *stream;
    fsmn_event event;
    unsigned events;
    unsigned first_frames;
    double first_logits[FSMN_LOGIT_COUNT];
    int reject_next;
    int checked_reentry;
} observer;

typedef struct {
    fsmn_event event;
    unsigned events;
    uint64_t frames;
    uint64_t logits_digest;
    uint64_t delivery_end;
} chunk_trace;

static unsigned char *read_pcm(const char *path, size_t *bytes)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        return NULL;
    }
    unsigned char *buffer = malloc(128 * 1024);
    if (buffer) {
        *bytes = fread(buffer, 1, 128 * 1024, file);
    }
    int invalid = !buffer || !*bytes || fgetc(file) != EOF || ferror(file);
    if (fclose(file)) {
        invalid = 1;
    }
    if (invalid) {
        free(buffer);
        return NULL;
    }
    return buffer;
}

static int on_event(void *user, const fsmn_event *event)
{
    observer *seen = user;
    seen->event = *event;
    ++seen->events;
    return 0;
}

static int on_frame(void *user, uint64_t frame, uint64_t dependency, uint64_t delivery,
                    const double *feature, const double *logits)
{
    observer *seen = user;
    if (dependency > delivery || !feature || !logits) {
        return 1;
    }
    if (frame == 0) {
        if (!seen->first_frames) {
            memcpy(seen->first_logits, logits, sizeof(seen->first_logits));
        } else if (memcmp(seen->first_logits, logits, sizeof(seen->first_logits))) {
            return 1;
        }
        ++seen->first_frames;
    }
    if (!seen->checked_reentry) {
        size_t consumed = 1;
        if (r1_adla_feed(seen->stream, NULL, 0, &consumed) != FSMN_BAD_STATE || consumed) {
            return 1;
        }
        seen->checked_reentry = 1;
    }
    if (seen->reject_next) {
        seen->reject_next = 0;
        return 1;
    }
    return 0;
}

static int feed_clip(observer *seen, const unsigned char *pcm, size_t bytes, size_t *offset)
{
    const size_t left = bytes - *offset;
    const size_t chunk = left < 641 ? left : 641;
    size_t consumed = 0;
    if (chunk && (r1_adla_feed(seen->stream, pcm + *offset, chunk, &consumed) || consumed != chunk)) {
        return 1;
    }
    *offset += consumed;
    return 0;
}

enum capture_case { CONTIGUOUS, MISSING_SEQUENCE, MISSING_TIME };

static int capture_clip(r1_adla_stream *stream, const unsigned char *pcm,
                        size_t bytes, enum capture_case scenario)
{
    r1_adla_capture capture = {0};
    if (r1_adla_capture_start(&capture, stream, 0) != FSMN_OK) {
        return 1;
    }
    r1_adla_pcm_clock initial;
    if (r1_adla_get_pcm_clock(stream, &initial) != FSMN_OK) {
        return 1;
    }
    for (size_t offset = 0; offset < bytes; offset += 640) {
        const size_t chunk = bytes - offset < 640 ? bytes - offset : 640;
        const int after_break = offset >= 21760;
        r1_adla_capture_meta meta = {
            .sequence = offset / 640 + (after_break && scenario == MISSING_SEQUENCE),
            .capture_ms = offset / 32 + (after_break && scenario == MISSING_TIME ? 20u : 0u),
            .sample_rate = 16000,
            .channels = 1,
            .format = R1_ADLA_CAPTURE_PCM_S16LE,
        };
        if (offset == 640) {
            r1_adla_capture_meta malformed = meta;
            malformed.channels = 2;
            if (r1_adla_capture_push(&capture, &malformed, pcm + offset, chunk) != FSMN_BAD_ARGUMENT) {
                return 1;
            }
        }
        r1_adla_capture_span span;
        const int new_segment = after_break && scenario != CONTIGUOUS;
        if (r1_adla_capture_push_with_span(&capture, &meta, pcm + offset, chunk, &span) != FSMN_OK ||
            span.segment != initial.segment + new_segment ||
            span.segment_origin != (new_segment ? 21760u / 2 : 0) ||
            span.first_sample != offset / 2 || span.end_sample != (offset + chunk) / 2) {
            return 1;
        }
        const r1_adla_capture_span committed = span;
        if (r1_adla_capture_push_with_span(&capture, &meta, pcm + offset, chunk, &span) != R1_ADLA_CAPTURE_STALE ||
            span.segment != committed.segment || span.segment_origin != committed.segment_origin ||
            span.first_sample != committed.first_sample || span.end_sample != committed.end_sample) {
            return 1;
        }
    }
    return r1_adla_finish(stream) != FSMN_OK;
}

static int chunk_event(void *user, const fsmn_event *event)
{
    chunk_trace *trace = user;
    if (++trace->events != 1 || event->first_token_frame > event->model_frame ||
        event->dependency_end_sample > event->delivery_end_sample ||
        event->delivery_end_sample != trace->delivery_end) {
        return 1;
    }
    trace->event = *event;
    return 0;
}

static int chunk_frame(void *user, uint64_t frame, uint64_t dependency, uint64_t delivery,
                       const double *feature, const double *logits)
{
    chunk_trace *trace = user;
    if (frame != trace->frames || dependency > delivery || delivery != trace->delivery_end ||
        !feature || !logits) {
        return 1;
    }
    /* The digest tests exact model-frame parity without storing the logits. */
    const unsigned char *raw = (const unsigned char *)logits;
    for (size_t i = 0; i < FSMN_LOGIT_COUNT * sizeof(*logits); ++i) {
        trace->logits_digest ^= raw[i];
        trace->logits_digest *= UINT64_C(1099511628211);
    }
    ++trace->frames;
    return 0;
}

static int equal_chunk_trace(const chunk_trace *expected, const chunk_trace *actual)
{
    return expected->frames == actual->frames && expected->logits_digest == actual->logits_digest &&
           expected->events == actual->events &&
           expected->event.keyword_id == actual->event.keyword_id &&
           expected->event.model_frame == actual->event.model_frame &&
           expected->event.first_token_frame == actual->event.first_token_frame &&
           expected->event.dependency_end_sample == actual->event.dependency_end_sample;
}

static int feed_chunk_trace(r1_adla_stream *stream, chunk_trace *trace, const unsigned char *pcm,
                            size_t bytes, size_t block, uint64_t origin)
{
    for (size_t offset = 0; offset < bytes;) {
        const size_t left = bytes - offset;
        const size_t chunk = left < block ? left : block;
        size_t consumed = 0;
        trace->delivery_end = origin + (offset + chunk) / 2;
        if (r1_adla_feed(stream, pcm + offset, chunk, &consumed) != FSMN_OK || consumed != chunk) {
            return 1;
        }
        offset += chunk;
    }
    return 0;
}

static int check_chunk_sizes(r1_adla_stream *stream, chunk_trace *trace,
                             const unsigned char *pcm, size_t bytes, unsigned keyword)
{
    const size_t sizes[] = {640, 1, 639, 641, 4096};
    chunk_trace expected = {0};
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        if (r1_adla_reset(stream, 0) != FSMN_OK) {
            return 1;
        }
        *trace = (chunk_trace){.logits_digest = UINT64_C(14695981039346656037)};
        if (feed_chunk_trace(stream, trace, pcm, bytes, sizes[i], 0) ||
            r1_adla_finish(stream) != FSMN_OK || trace->events != 1 ||
            trace->event.keyword_id != keyword) {
            return 1;
        }
        if (i == 0) {
            expected = *trace;
        } else if (!equal_chunk_trace(&expected, trace)) {
            return 1;
        }
    }
    return 0;
}

#if defined(R1_ADLA_RESEARCH_K2_REPEAT_PENDING) || defined(R1_ADLA_RESEARCH_K2_SOFT_PATH)
static int check_pending_cut(r1_adla_stream *stream, chunk_trace *trace,
                             const unsigned char *pcm, size_t bytes, unsigned keyword)
{
    /* The fixture needs one additional frame to emit a deferred wake event. */
    const uint64_t hop = 480;
    if (check_chunk_sizes(stream, trace, pcm, bytes, keyword) ||
        trace->event.dependency_end_sample <= hop ||
        trace->event.dependency_end_sample > bytes / 2) {
        return 1;
    }
    const size_t cut = (size_t)(trace->event.dependency_end_sample - hop) * 2;
    for (unsigned interrupted = 0; interrupted <= 1; ++interrupted) {
        *trace = (chunk_trace){0};
        if (r1_adla_reset(stream, 0) != FSMN_OK ||
            feed_chunk_trace(stream, trace, pcm, cut, 640, 0) || trace->events) {
            return 1;
        }
        if (interrupted) {
            const unsigned char quiet[2880] = {0};
            if (r1_adla_notify_gap(stream, cut / 2) != FSMN_OK) {
                return 1;
            }
            *trace = (chunk_trace){0};
            if (feed_chunk_trace(stream, trace, quiet, sizeof(quiet), 640, cut / 2) ||
                !trace->frames || trace->events) {
                return 1;
            }
        }
        if (r1_adla_finish(stream) != FSMN_OK || trace->events) {
            return 1;
        }
    }
    return 0;
}
#endif

#define REQUIRE(test) do { \
    if (!(test)) { fprintf(stderr, "Line %d: %s failed\n", __LINE__, #test); goto done; } \
} while (0)

int main(int argc, char **argv)
{
#if defined(R1_ADLA_RESEARCH_K2_REPEAT_PENDING) || defined(R1_ADLA_RESEARCH_K2_SOFT_PATH)
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    const char *optional_fixture = " [pending.pcm [K1]]";
    const int with_pending = argc == 6 || (argc == 7 && !strcmp(argv[6], "K1"));
    const unsigned pending_keyword = argc == 7 ? 1 : 2;
#else
    const char *optional_fixture = " [K2-pending.pcm]";
    const int with_pending = argc == 6;
    const unsigned pending_keyword = 2;
#endif
#else
    const char *optional_fixture = "";
    const int with_pending = 0;
#endif
    if (argc != 5 && !with_pending) {
        fprintf(stderr, "Usage: %s MODEL.adla FRONTEND.f32le K1.pcm K2.pcm%s\n",
                argv[0], optional_fixture);
        return 2;
    }
    size_t table_bytes = 0, k1_bytes = 0, k2_bytes = 0;
    unsigned char *tables = read_pcm(argv[2], &table_bytes);
    unsigned char *k1 = read_pcm(argv[3], &k1_bytes);
    unsigned char *k2 = read_pcm(argv[4], &k2_bytes);
    observer a = {.reject_next = 1}, b = {0}, capture = {0};
    chunk_trace chunks = {0};
    r1_adla_stream *chunk_stream = NULL;
#if defined(R1_ADLA_RESEARCH_K2_REPEAT_PENDING) || defined(R1_ADLA_RESEARCH_K2_SOFT_PATH)
    size_t pending_bytes = 0;
    unsigned char *pending = with_pending ? read_pcm(argv[5], &pending_bytes) : NULL;
#endif
    r1_adla_model *shared = NULL;
    int result = 1;
    REQUIRE(tables && k1 && k2 && k1_bytes > 1601 && k2_bytes > 2001);
    shared = r1_adla_model_load(argv[1]);
    REQUIRE(shared);
    a.stream = r1_adla_create_from_model(shared, tables, table_bytes, 0, on_event, on_frame, &a, NULL);
    b.stream = r1_adla_create_from_model(shared, tables, table_bytes, 0, on_event, on_frame, &b, NULL);
    capture.stream = r1_adla_create_from_model(shared, tables, table_bytes, 0, on_event, NULL, &capture, NULL);
    chunk_stream = r1_adla_create_from_model(shared, tables, table_bytes, 0,
                                            chunk_event, chunk_frame, &chunks, NULL);
    r1_adla_model_release(shared);
    shared = NULL;
    REQUIRE(a.stream && b.stream && capture.stream && chunk_stream && k2_bytes > 21760);
    size_t consumed = 0, a_offset = 0, b_offset = 0;
    REQUIRE(r1_adla_feed(a.stream, k1, 1601, &consumed) == FSMN_CALLBACK_ERROR);
    REQUIRE(consumed > 0 && consumed <= 1601 && a.checked_reentry);
    REQUIRE(r1_adla_feed(a.stream, k1, 1601, &consumed) == FSMN_BAD_STATE && !consumed);
    REQUIRE(r1_adla_notify_gap(a.stream, 0) == FSMN_RANGE_ERROR);
    REQUIRE(r1_adla_feed(b.stream, k2, 2001, &b_offset) == FSMN_OK && b_offset == 2001);
    REQUIRE(r1_adla_notify_gap(a.stream, 50000) == FSMN_OK);
    while (a_offset < k1_bytes || b_offset < k2_bytes) {
        REQUIRE(!feed_clip(&a, k1, k1_bytes, &a_offset));
        REQUIRE(!feed_clip(&b, k2, k2_bytes, &b_offset));
    }
    REQUIRE(r1_adla_finish(a.stream) == FSMN_OK && r1_adla_finish(b.stream) == FSMN_OK);
    REQUIRE(r1_adla_finish(a.stream) == FSMN_BAD_STATE);
    REQUIRE(a.events == 1 && a.event.keyword_id == 1 && a.event.segment == 1);
    REQUIRE(a.event.model_frame == 26 && a.event.dependency_end_sample == 63200);
    REQUIRE(b.events == 1 && b.event.keyword_id == 2 && b.event.segment == 0);
    REQUIRE(b.event.model_frame == 33 && b.event.dependency_end_sample == 16560);
    REQUIRE(a.first_frames == 2 && b.first_frames == 1);
    REQUIRE(r1_adla_reset(a.stream, 0) == FSMN_OK);
    REQUIRE(r1_adla_feed(a.stream, k1, 1601, &consumed) == FSMN_OK && consumed == 1601);
    REQUIRE(a.first_frames == 3);
    REQUIRE(r1_adla_reset(a.stream, 0) == FSMN_OK);
    REQUIRE(r1_adla_feed(a.stream, k1, 1, &consumed) == FSMN_OK && consumed == 1);
    REQUIRE(r1_adla_finish(a.stream) == FSMN_BACKEND_ERROR);
    REQUIRE(!capture_clip(capture.stream, k2, k2_bytes, CONTIGUOUS));
    REQUIRE(capture.events == 1 && capture.event.keyword_id == 2 &&
            capture.event.dependency_end_sample == 16560 && capture.event.segment == 1);
    REQUIRE(!capture_clip(capture.stream, k2, k2_bytes, MISSING_SEQUENCE));
    REQUIRE(!capture_clip(capture.stream, k2, k2_bytes, MISSING_TIME));
    REQUIRE(capture.events == 1);
    REQUIRE(!capture_clip(capture.stream, k1, k1_bytes, CONTIGUOUS));
    REQUIRE(capture.events == 2 && capture.event.keyword_id == 1 &&
            capture.event.dependency_end_sample == 13200 && capture.event.segment == 6);
    REQUIRE(!check_chunk_sizes(chunk_stream, &chunks, k1, k1_bytes, 1));
    REQUIRE(!check_chunk_sizes(chunk_stream, &chunks, k2, k2_bytes, 2));
#if defined(R1_ADLA_RESEARCH_K2_REPEAT_PENDING) || defined(R1_ADLA_RESEARCH_K2_SOFT_PATH)
    if (with_pending) {
        REQUIRE(pending && !check_pending_cut(chunk_stream, &chunks, pending,
                                              pending_bytes, pending_keyword));
        puts("ending input or cutting a gap before pending confirmation emits no wake event");
    }
#endif
    puts("two ADLA streams, shared model lifetime, callbacks, gap clocks, reset logits, and odd EOF passed");
    puts("capture metadata, duplicate rejection, sequence and timestamp gaps, and re-arm passed");
    puts("both wake phrases preserve logits and event identities across five feed block sizes");
    result = 0;
done:
    r1_adla_model_release(shared);
    if (a.stream && r1_adla_destroy(a.stream)) {
        result = 1;
    }
    if (b.stream && r1_adla_destroy(b.stream)) {
        result = 1;
    }
    if (capture.stream && r1_adla_destroy(capture.stream)) {
        result = 1;
    }
    if (chunk_stream && r1_adla_destroy(chunk_stream)) {
        result = 1;
    }
    free(tables);
    free(k1);
    free(k2);
#if defined(R1_ADLA_RESEARCH_K2_REPEAT_PENDING) || defined(R1_ADLA_RESEARCH_K2_SOFT_PATH)
    free(pending);
#endif
    return result;
}
