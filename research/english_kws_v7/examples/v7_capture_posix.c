#define _POSIX_C_SOURCE 200809L
#include "v7_capture_posix.h"
#include "../../../tools/sha256.h"

#include <inttypes.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int monotonic(void *user, uint64_t *ns)
{
    struct timespec value;
    (void)user;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0 || value.tv_sec < 0 ||
        (uint64_t)value.tv_sec > (UINT64_MAX - (uint64_t)value.tv_nsec) / UINT64_C(1000000000))
        return -1;
    *ns = (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
    return 0;
}

static size_t append(void *user, const void *bytes, size_t count)
{
    FILE *file = user;
    size_t written = fwrite(bytes, 1u, count, file);
    /* Retain the original partial write. No retry or seek/truncate repair. */
    if (written != count) return written;
    return fflush(file) == 0 ? count : 0u;
}

static int close_original(FILE **file)
{
    int failed = 0;
    if (*file) {
        if (fflush(*file) != 0) failed = 1;
        if (fsync(fileno(*file)) != 0) failed = 1;
        if (fclose(*file) != 0) failed = 1;
        *file = NULL;
    }
    return failed;
}

static int finalize(en_v7_posix_capture *e, int result)
{
    char journal_sha[65] = "", pcm_sha[65] = "";
    int io_failed;
    int written;
    if (e->finalized) return e->capture.status ? e->capture.status : EN_V7_CAPTURE_BAD_STATE;
    e->finalized = 1;
    io_failed = close_original(&e->journal);
    io_failed |= close_original(&e->pcm);
    if (kws_sha256_file_hex(e->journal_path, journal_sha) != 1 ||
        kws_sha256_file_hex(e->pcm_path, pcm_sha) != 1) io_failed = 1;
    if (io_failed && !e->capture.status) e->capture.status = EN_V7_CAPTURE_IO;
    if (result != EN_V7_CAPTURE_OK && !e->capture.status) e->capture.status = result;
    if (!e->outcome) return EN_V7_CAPTURE_IO;
    written = fprintf(e->outcome,
        "{\"schema\":\"ssc305-v7-capture-outcome-v1\",\"status\":\"%s\","
        "\"capture_status\":%d,\"runtime_status\":%d,\"journal_write_failed\":%s,"
        "\"journal_sha256\":\"%s\",\"pcm_sha256\":\"%s\","
        "\"records\":%" PRIu64 ",\"samples\":%" PRIu64
        ",\"blocks\":%" PRIu64 ",\"callbacks\":%" PRIu64
        ",\"observed_bad_clock_ns\":%" PRIu64
        ",\"short_write_expected\":%zu,\"short_write_returned\":%zu}\n",
        e->capture.complete && !e->capture.status ? "COMPLETE" : "FAILED",
        e->capture.status, e->capture.runtime_status,
        e->capture.journal_write_failed ? "true" : "false", journal_sha, pcm_sha,
        e->capture.records, e->capture.next_sample, e->capture.blocks, e->capture.callbacks,
        e->capture.observed_bad_clock_ns, e->capture.short_write_expected,
        e->capture.short_write_returned);
    io_failed = written < 0;
    io_failed |= close_original(&e->outcome);
    if (io_failed) {
        if (!e->capture.status) e->capture.status = EN_V7_CAPTURE_IO;
    }
    return e->capture.status;
}

int en_v7_posix_open(en_v7_posix_capture *e, const char *directory,
                    uint32_t mode, const char *case_id,
                    const char *session_id, const char *clock_id,
                    en_v7_kws_stream *stream, en_v7_kws_model *model,
                    const void *pack, size_t pack_bytes,
                    const uint8_t *binding, size_t binding_bytes,
                    const en_v7_device_identity *device)
{
    en_v7_capture_io io;
    int n1, n2, n3, status;
    if (!e || !directory || e->capture.magic || e->finalized) return EN_V7_CAPTURE_BAD_ARGUMENT;
    n1 = snprintf(e->journal_path, sizeof e->journal_path, "%s/journal.jsonl", directory);
    n2 = snprintf(e->pcm_path, sizeof e->pcm_path, "%s/input.s16le", directory);
    n3 = snprintf(e->outcome_path, sizeof e->outcome_path, "%s/outcome.json", directory);
    if (n1 < 0 || n2 < 0 || n3 < 0 || (size_t)n1 >= sizeof e->journal_path ||
        (size_t)n2 >= sizeof e->pcm_path || (size_t)n3 >= sizeof e->outcome_path)
        return EN_V7_CAPTURE_BAD_ARGUMENT;
    if (mkdir(directory, 0700) != 0) return EN_V7_CAPTURE_IO;
    e->outcome = fopen(e->outcome_path, "wbx");
    e->journal = fopen(e->journal_path, "wbx");
    e->pcm = fopen(e->pcm_path, "wbx");
    if (!e->outcome || !e->journal || !e->pcm) return finalize(e, EN_V7_CAPTURE_IO);
    io = (en_v7_capture_io){monotonic, NULL, append, e->journal, append, e->pcm, session_id, clock_id};
    status = en_v7_capture_start(&e->capture, mode, case_id, &io, stream, model,
                                 pack, pack_bytes, binding, binding_bytes, device);
    if (!status) {
        memcpy(e->loaded_pack_sha256, binding + 28u, 64u);
        e->loaded_pack_sha256[64] = 0;
        memcpy(e->loaded_binding_sha256, device->binding_sha256, 65u);
    }
    return status == EN_V7_CAPTURE_OK ? status : finalize(e, status);
}

int en_v7_posix_afe_block(en_v7_posix_capture *e, const int16_t *pcm,
                        size_t count, uint64_t first_sample,
                        uint64_t capture_first_ns, uint64_t capture_after_ns,
                        uint64_t dropped_samples, uint32_t resets)
{
    int status;
    if (!e || e->finalized) return EN_V7_CAPTURE_BAD_STATE;
    status = en_v7_capture_feed(&e->capture, pcm, count, first_sample,
                                capture_first_ns, capture_after_ns, dropped_samples, resets);
    return status == EN_V7_CAPTURE_OK ? status : finalize(e, status);
}

int en_v7_posix_source_end(en_v7_posix_capture *e, uint64_t edge_ns, uint32_t alignment)
{
    int status;
    if (!e || e->finalized) return EN_V7_CAPTURE_BAD_STATE;
    status = en_v7_capture_source_end(&e->capture, edge_ns, alignment);
    return status == EN_V7_CAPTURE_OK ? status : finalize(e, status);
}

int en_v7_posix_finish(en_v7_posix_capture *e)
{
    if (!e || e->finalized) return EN_V7_CAPTURE_BAD_STATE;
    return finalize(e, en_v7_capture_finish(&e->capture));
}

int en_v7_posix_abort(en_v7_posix_capture *e)
{
    if (!e || e->finalized) return EN_V7_CAPTURE_BAD_STATE;
    return finalize(e, en_v7_capture_abort(&e->capture));
}

int en_v7_posix_report_final_return(en_v7_posix_capture *e,
                                  int returned_status, FILE *channel)
{
    char journal_sha[65] = "", pcm_sha[65] = "", outcome_sha[65] = "";
    int failed = 0, written;
    if (!e || !channel || !e->finalized || e->terminal_reported || returned_status != e->capture.status)
        return EN_V7_CAPTURE_BAD_STATE;
    e->terminal_reported = 1;
    if (kws_sha256_file_hex(e->journal_path, journal_sha) != 1 ||
        kws_sha256_file_hex(e->pcm_path, pcm_sha) != 1 ||
        kws_sha256_file_hex(e->outcome_path, outcome_sha) != 1) failed = 1;
    written = fprintf(channel,
        "{\"schema\":\"ssc305-v7-capture-terminal-return-v1\",\"capture_status\":%d,"
        "\"runtime_status\":%d,\"session_id\":\"%s\",\"case_id\":\"%s\",\"mode\":\"%s\","
        "\"keyword_id\":%" PRIu32 ",\"loaded_pack_sha256\":\"%s\",\"loaded_binding_sha256\":\"%s\","
        "\"journal_sha256\":\"%s\",\"pcm_sha256\":\"%s\",\"outcome_sha256\":\"%s\"}\n",
        returned_status, e->capture.runtime_status, e->capture.session_id, e->capture.case_id,
        e->capture.mode == EN_V7_CAPTURE_TRIAL ? "trial" : "resource", e->capture.keyword_id,
        e->loaded_pack_sha256, e->loaded_binding_sha256, journal_sha, pcm_sha, outcome_sha);
    if (written < 0 || fflush(channel) != 0) failed = 1;
    return failed ? EN_V7_CAPTURE_IO : EN_V7_CAPTURE_OK;
}
