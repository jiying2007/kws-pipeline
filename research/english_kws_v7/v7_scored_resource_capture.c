#define _POSIX_C_SOURCE 200809L
#include "v7_scored_resource_capture.h"
#include "../../tools/sha256.h"

#include <inttypes.h>
#include <string.h>
#include <time.h>

int en_v7_scored_resource_now(uint64_t *ns)
{
    struct timespec t;
    if (!ns) return EN_V7_KWS_BAD_ARGUMENT;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0 || t.tv_sec < 0 ||
        t.tv_nsec < 0 || t.tv_nsec >= 1000000000L ||
        (uint64_t)t.tv_sec > (UINT64_MAX - (uint64_t)t.tv_nsec) / UINT64_C(1000000000))
        return EN_V7_KWS_BAD_CLOCK;
    *ns = (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
    return EN_V7_KWS_OK;
}

int en_v7_scored_resource_start(en_v7_scored_resource_capture *ctx, en_v7_kws_model *model,
    const void *pack, size_t pack_bytes, const uint8_t *record, size_t record_bytes,
    const en_v7_device_identity *device, uint64_t epoch)
{
    int status;
    if (!ctx) return EN_V7_KWS_BAD_ARGUMENT;
    if (ctx->feeding || ctx->active) return EN_V7_KWS_BAD_STATE;
    if (ctx->used_epoch && epoch <= ctx->capture.epoch) return EN_V7_KWS_BAD_CLOCK;
    status = en_v7_scored_capture_device_start(&ctx->capture, model, pack, pack_bytes,
                                                record, record_bytes, device, epoch);
    if (status != EN_V7_KWS_OK) return status;
    /* device_start checks the independently pinned SHA against the exact record. */
    kws_sha256_memory_hex(record, record_bytes, ctx->loaded_binding_sha256);
    ctx->sequence = ctx->next_sample = ctx->last_ready_ns = ctx->last_complete_ns = 0u;
    ctx->used_epoch = ctx->active = 1u;
    return EN_V7_KWS_OK;
}

int en_v7_scored_resource_retire(en_v7_scored_resource_capture *ctx)
{
    if (!ctx) return EN_V7_KWS_BAD_ARGUMENT;
    if (ctx->feeding) return EN_V7_KWS_BAD_STATE;
    ctx->active = 0u;
    return EN_V7_KWS_OK;
}

int en_v7_scored_resource_feed(en_v7_scored_resource_capture *ctx, uint64_t epoch,
    const int16_t *pcm, size_t count, uint64_t first_sample, uint64_t ready_ns,
    en_v7_capture_epoch_callback callback, void *user, en_v7_scored_resource_row *row)
{
    en_v7_scored_resource_row r;
    int status;
    if (!ctx) return EN_V7_KWS_BAD_ARGUMENT;
    if (!ctx->active || ctx->feeding) return EN_V7_KWS_BAD_STATE;
    if (!row || !callback || !pcm || count == 0u || count > EN_V7_KWS_MAX_FEED) {
        status = EN_V7_KWS_BAD_ARGUMENT;
        goto fail;
    }
    if (epoch != ctx->capture.epoch || first_sample != ctx->next_sample ||
        count > UINT64_MAX - first_sample || ctx->sequence == UINT64_MAX ||
        (ctx->sequence != 0u && ready_ns <= ctx->last_ready_ns)) {
        status = EN_V7_KWS_BAD_CLOCK;
        goto fail;
    }
    if (en_v7_scored_resource_now(&r.processing_start_ns) != EN_V7_KWS_OK ||
        ready_ns > r.processing_start_ns || r.processing_start_ns < ctx->last_complete_ns) {
        status = EN_V7_KWS_BAD_CLOCK;
        goto fail;
    }
    ctx->feeding = 1u;
    status = en_v7_capture_epoch_feed(&ctx->capture, epoch, pcm, count, first_sample, callback, user);
    ctx->feeding = 0u;
    if (status != EN_V7_KWS_OK) goto fail;
    if (en_v7_scored_resource_now(&r.processing_complete_ns) != EN_V7_KWS_OK ||
        r.processing_complete_ns < r.processing_start_ns) {
        status = EN_V7_KWS_BAD_CLOCK;
        goto fail;
    }
    r.sequence = ctx->sequence++;
    r.ready_ns = ready_ns;
    r.samples = count;
    memcpy(r.loaded_binding_sha256, ctx->loaded_binding_sha256, sizeof(r.loaded_binding_sha256));
    ctx->next_sample += count;
    ctx->last_ready_ns = ready_ns;
    ctx->last_complete_ns = r.processing_complete_ns;
    *row = r;
    return EN_V7_KWS_OK;
fail:
    ctx->active = 0u;
    return status;
}

static int valid_id(const char *p)
{
    if (!p || !*p) return 0;
    while (*p) {
        unsigned char c = (unsigned char)*p++;
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '.' || c == ':' || c == '-'))
            return 0;
    }
    return 1;
}

static int valid_sha(const char p[65])
{
    for (size_t i = 0u; i < 64u; ++i) {
        if (!((p[i] >= '0' && p[i] <= '9') || (p[i] >= 'a' && p[i] <= 'f'))) return 0;
    }
    return p[64] == '\0';
}

int en_v7_scored_resource_write(FILE *stream, const en_v7_scored_resource_row *row,
    const char *session_id, const char *clock_id)
{
    if (!stream || !row || !valid_id(session_id) || !valid_id(clock_id) ||
        !valid_sha(row->loaded_binding_sha256) || row->samples == 0u ||
        row->samples > EN_V7_KWS_MAX_FEED || row->ready_ns > row->processing_start_ns ||
        row->processing_start_ns > row->processing_complete_ns)
        return EN_V7_KWS_BAD_ARGUMENT;
    return fprintf(stream,
        "{\"session_id\":\"%s\",\"clock_id\":\"%s\",\"sequence\":%" PRIu64
        ",\"samples\":%zu,\"ready_ns\":%" PRIu64 ",\"processing_start_ns\":%" PRIu64
        ",\"processing_complete_ns\":%" PRIu64 ",\"processing_ns\":%" PRIu64
        ",\"dropped_samples\":0,\"resets\":0,\"loaded_binding_sha256\":\"%s\"}\n",
        session_id, clock_id, row->sequence, row->samples, row->ready_ns,
        row->processing_start_ns, row->processing_complete_ns,
        row->processing_complete_ns - row->processing_start_ns, row->loaded_binding_sha256) < 0
        ? EN_V7_KWS_BAD_STATE : EN_V7_KWS_OK;
}
