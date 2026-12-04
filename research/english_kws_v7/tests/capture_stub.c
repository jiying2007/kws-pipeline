/* Link-time test double only. Never installed or linked into runtime/capture.
 * No model weights, FFT, FSMN, neural call, real audio or device are exercised. */
#define _POSIX_C_SOURCE 200809L
#include "v7_capture.h"
#include "../examples/v7_capture_posix.h"
#include "../../../tools/sha256.h"

#include <inttypes.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const char *scenario;
static uint64_t fake_ns = UINT64_C(1000000000), stub_samples;
static unsigned start_calls, feed_calls;
static int make_event, force_clock_failure, once_short;
static uint32_t keyword;
static FILE *fault_outcome;
static int fault_mode, fault_hit;

int __real_fsync(int fd);
int __real_fclose(FILE *stream);
int __wrap_fsync(int fd)
{
    if (fault_mode == 1 && !fault_hit && fault_outcome && fd == fileno(fault_outcome)) {
        fault_hit = 1;
        errno = EIO;
        return -1;
    }
    return __real_fsync(fd);
}
int __wrap_fclose(FILE *stream)
{
    if (fault_mode == 2 && !fault_hit && stream == fault_outcome) {
        int result = __real_fclose(stream);
        fault_hit = 1;
        (void)result;
        errno = EIO;
        return EOF;
    }
    return __real_fclose(stream);
}

/* The test compile renames clock_gettime only in its separate example object. */
int fixture_clock_gettime(clockid_t clock_id, struct timespec *value)
{
    (void)clock_id;
    value->tv_sec = (time_t)(fake_ns / UINT64_C(1000000000));
    value->tv_nsec = (long)(fake_ns % UINT64_C(1000000000));
    fake_ns += UINT64_C(1000000);
    return 0;
}

int en_v7_device_start(en_v7_kws_stream *stream, en_v7_kws_model *model,
                       const void *pack, size_t pack_bytes,
                       const uint8_t *binding, size_t binding_bytes,
                       const en_v7_device_identity *device)
{
    (void)stream; (void)model; (void)pack; (void)pack_bytes;
    (void)binding; (void)binding_bytes;
    ++start_calls;
    keyword = device->keyword_id;
    return strcmp(scenario, "startup_failure") == 0 ? EN_V7_KWS_BAD_MODEL : EN_V7_KWS_OK;
}

int en_v7_kws_feed(en_v7_kws_stream *stream, const int16_t *pcm,
                   size_t count, uint64_t first,
                   en_v7_kws_frame_callback callback, void *user)
{
    (void)stream;
    ++feed_calls;
    if (strcmp(scenario, "runtime_failure") == 0) return EN_V7_KWS_BAD_NUMERIC;
    if (!pcm || count > 160u || first != stub_samples) return EN_V7_KWS_BAD_CLOCK;
    for (size_t i = 0; i < count; ++i) {
        ++stub_samples;
        if (stub_samples >= 512u && (stub_samples - 512u) % 160u == 0u) {
            uint64_t frame = (stub_samples - 512u) / 160u;
            float logits[4] = {0, 0, 0, 0};
            en_v7_ctc_event event = {0, 0, stub_samples};
            if (make_event && frame == 0u) {
                event.detected = 1u;
                event.keyword_id = strcmp(scenario, "wrong_callback") == 0 ? 3u : keyword;
                fake_ns = strcmp(scenario, "callback_clock_regression") == 0
                    ? UINT64_C(900000000) : UINT64_C(1250000000);
            }
            callback(user, logits, frame, stub_samples, &event);
        }
    }
    return EN_V7_KWS_OK;
}

static int fake_clock(void *user, uint64_t *value)
{
    (void)user;
    *value = fake_ns;
    if (force_clock_failure) return -1;
    fake_ns += UINT64_C(1000000);
    return 0;
}

static size_t journal(void *user, const void *bytes, size_t count)
{
    const char *text = bytes;
    if (!once_short && (strcmp(scenario, "journal_short_start") == 0 ||
        (strcmp(scenario, "journal_short_callback") == 0 && strstr(text, "\"kind\":\"callback\"")))) {
        once_short = 1;
        return fwrite(bytes, 1u, count / 2u, user);
    }
    return fwrite(bytes, 1u, count, user);
}

static size_t pcm_sink(void *user, const void *bytes, size_t count)
{
    if (strcmp(scenario, "pcm_short") == 0 && !once_short) {
        once_short = 1;
        return fwrite(bytes, 1u, count - 2u, user);
    }
    return fwrite(bytes, 1u, count, user);
}

int main(int argc, char **argv)
{
    static en_v7_capture capture;
    static en_v7_kws_stream stream;
    static en_v7_kws_model model;
    static int16_t samples[16000];
    uint8_t binding[EN_V7_BINDING_BYTES];
    char journal_path[4096], pcm_path[4096], outcome_path[4096];
    char binding_sha[65], journal_sha[65], pcm_sha[65], outcome_sha[65], pack_sha[65], frontend[65], firmware[65];
    FILE *input, *j, *p, *o;
    int status, extra = 0;
    uint32_t mode;
    if (argc != 8) return 2;
    scenario = argv[1];
    make_event = atoi(argv[6]);
    samples[0] = (int16_t)atoi(argv[7]);
    mode = strcmp(scenario, "resource") == 0 ? EN_V7_CAPTURE_RESOURCE : EN_V7_CAPTURE_TRIAL;
    input = fopen(argv[3], "rb");
    if (!input || fread(binding, 1u, sizeof binding, input) != sizeof binding) return 2;
    fclose(input);
    kws_sha256_memory_hex(binding, sizeof binding, binding_sha);
    memcpy(pack_sha, binding + 28u, 64u); pack_sha[64] = 0;
    memcpy(frontend, binding + 92u, 64u); frontend[64] = 0;
    memcpy(firmware, binding + 156u, 64u); firmware[64] = 0;
    if (strncmp(scenario, "posix", 5u) == 0) {
        static en_v7_posix_capture example;
        int reported;
        en_v7_device_identity identity = {(uint32_t)binding[8], binding_sha, frontend, firmware};
        status = en_v7_posix_open(&example, argv[2], EN_V7_CAPTURE_RESOURCE, NULL,
            argv[4], "fixture-monotonic", &stream, &model, NULL, 0, binding, sizeof binding, &identity);
        fault_outcome = example.outcome;
        fault_mode = strncmp(scenario, "posix_fsync_failure", 19u) == 0 ? 1 :
                     strcmp(scenario, "posix_fclose_failure") == 0 ? 2 : 0;
        fake_ns = UINT64_C(2001000000);
        if (!status) status = en_v7_posix_afe_block(&example, samples, 16000u, 0u,
            UINT64_C(1000000000), UINT64_C(2000000000), 0u, 0u);
        if (!status) status = en_v7_posix_finish(&example);
        reported = en_v7_posix_report_final_return(&example, status, stdout);
        if (!example.finalized)
            printf("{\"capture_status\":%d}\n", status);
        fprintf(stderr, "{\"model_calls\":0,\"startup_stub_calls\":%u,\"feed_stub_calls\":%u,\"fault_hit\":%d}\n",
                start_calls, feed_calls, fault_hit);
        if (strcmp(scenario, "posix_fsync_failure_exit0") == 0) return 0;
        return status || reported ? 1 : 0;
    }
    if (snprintf(journal_path, sizeof journal_path, "%s/journal.jsonl", argv[2]) < 0 ||
        snprintf(pcm_path, sizeof pcm_path, "%s/input.s16le", argv[2]) < 0 ||
        snprintf(outcome_path, sizeof outcome_path, "%s/outcome.json", argv[2]) < 0) return 2;
    j = fopen(journal_path, "wbx"); p = fopen(pcm_path, "wbx");
    if (!j || !p) return 2;
    en_v7_capture_io io = {fake_clock, NULL, journal, j, pcm_sink, p, argv[4], "fixture-monotonic"};
    en_v7_device_identity identity = {(uint32_t)binding[8], binding_sha, frontend, firmware};
    status = en_v7_capture_start(&capture, mode, mode == EN_V7_CAPTURE_TRIAL ? argv[5] : NULL,
                                &io, &stream, &model, NULL, 0, binding, sizeof binding, &identity);
    if (!status) {
        size_t limit = strcmp(scenario, "idle_window") == 0 ? 1u :
                       strcmp(scenario, "early_stop") == 0 ? 90u : 100u;
        if (strcmp(scenario, "clock_failure") == 0) force_clock_failure = 1;
        for (size_t i = 0; i < limit && !status; ++i) {
            uint64_t first_capture = UINT64_C(1000000000) + i * UINT64_C(10000000);
            uint64_t after_capture = first_capture + UINT64_C(10000000);
            if (fake_ns < after_capture + UINT64_C(1000000)) fake_ns = after_capture + UINT64_C(1000000);
            if (strcmp(scenario, "clock_regression") == 0) fake_ns = UINT64_C(900000000);
            if (strcmp(scenario, "capture_gap") == 0 && i == 1u) ++first_capture;
            if (strcmp(scenario, "future_interval") == 0) after_capture += UINT64_C(1000000000);
            status = en_v7_capture_feed(&capture, samples + i * 160u, 160u,
                strcmp(scenario, "gap") == 0 ? 1u : i * 160u,
                first_capture, after_capture,
                strcmp(scenario, "drop") == 0 ? 1u : 0u,
                strcmp(scenario, "reset") == 0 ? 1u : 0u);
        }
    }
    if (!status && mode == EN_V7_CAPTURE_TRIAL && strcmp(scenario, "missing_edge") != 0) {
        if (fake_ns < UINT64_C(1300000000)) fake_ns = UINT64_C(1300000000);
        status = en_v7_capture_source_end(&capture,
            strcmp(scenario, "future_edge") == 0 ? fake_ns + UINT64_C(100000000) : UINT64_C(1200000000),
            EN_V7_CAPTURE_GPIO);
        if (!status && strcmp(scenario, "duplicate_edge") == 0)
            status = en_v7_capture_source_end(&capture, UINT64_C(1200000000), EN_V7_CAPTURE_GPIO);
    }
    if (!status) {
        if (fake_ns < UINT64_C(2005000000)) fake_ns = UINT64_C(2005000000);
        if (strcmp(scenario, "idle_window") == 0) fake_ns = UINT64_C(100000000000);
        status = strcmp(scenario, "abort") == 0
            ? en_v7_capture_abort(&capture) : en_v7_capture_finish(&capture);
    }
    if (strcmp(scenario, "no_restart") == 0) {
        extra = en_v7_capture_start(&capture, mode, argv[5], &io, &stream, &model,
                                    NULL, 0, binding, sizeof binding, &identity);
    } else if (status) {
        unsigned prior = feed_calls;
        extra = en_v7_capture_feed(&capture, samples, 160u, capture.next_sample,
                                  capture.capture_after_ns, capture.capture_after_ns + UINT64_C(10000000), 0, 0);
        if (feed_calls != prior || extra != status) return 3;
    }
    if (fclose(j) != 0 || fclose(p) != 0) return 2;
    if (kws_sha256_file_hex(journal_path, journal_sha) != 1 ||
        kws_sha256_file_hex(pcm_path, pcm_sha) != 1) return 2;
    o = fopen(outcome_path, "wbx");
    if (!o) return 2;
    fprintf(o, "{\"schema\":\"ssc305-v7-capture-outcome-v1\",\"status\":\"%s\","
        "\"capture_status\":%d,\"runtime_status\":%d,\"journal_write_failed\":%s,"
        "\"journal_sha256\":\"%s\",\"pcm_sha256\":\"%s\",\"records\":%" PRIu64
        ",\"samples\":%" PRIu64 ",\"blocks\":%" PRIu64 ",\"callbacks\":%" PRIu64 "}\n",
        capture.complete && !status ? "COMPLETE" : "FAILED", status, capture.runtime_status,
        capture.journal_write_failed ? "true" : "false", journal_sha, pcm_sha,
        capture.records, capture.next_sample, capture.blocks, capture.callbacks);
    if (fclose(o) != 0) return 2;
    if (kws_sha256_file_hex(outcome_path, outcome_sha) != 1) return 2;
    printf("{\"schema\":\"ssc305-v7-capture-terminal-return-v1\",\"capture_status\":%d,\"runtime_status\":%d,"
        "\"session_id\":\"%s\",\"case_id\":\"%s\",\"mode\":\"%s\",\"keyword_id\":%u,"
        "\"loaded_pack_sha256\":\"%s\",\"loaded_binding_sha256\":\"%s\","
        "\"journal_sha256\":\"%s\",\"pcm_sha256\":\"%s\",\"outcome_sha256\":\"%s\"}\n",
        status, capture.runtime_status, capture.session_id, capture.case_id,
        mode == EN_V7_CAPTURE_TRIAL ? "trial" : "resource", capture.keyword_id,
        pack_sha, binding_sha, journal_sha, pcm_sha, outcome_sha);
    if (fflush(stdout) != 0) return 2;
    fprintf(stderr, "{\"startup_stub_calls\":%u,\"feed_stub_calls\":%u,\"model_calls\":0,"
        "\"extra_status\":%d,\"samples\":%" PRIu64 ",\"callbacks\":%" PRIu64 "}\n",
        start_calls, feed_calls, extra, capture.next_sample, capture.callbacks);
    if (strcmp(scenario, "signal_after_terminal") == 0) raise(SIGTERM);
    if (strcmp(scenario, "nonzero_after_terminal") == 0) return 9;
    return status ? 1 : 0;
}
