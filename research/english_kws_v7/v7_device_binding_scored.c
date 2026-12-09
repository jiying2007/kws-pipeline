#include "v7_device_binding_scored.h"
#include "../../tools/sha256.h"

#include <float.h>
#include <string.h>

_Static_assert(sizeof(double) == 8u && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
               "scored binding requires IEEE binary64");

static uint64_t read_little(const uint8_t *bytes, size_t count)
{
    uint64_t value = 0u;
    while (count > 0u) value = (value << 8u) | bytes[--count];
    return value;
}

static double read_double(const uint8_t *bytes)
{
    uint64_t bits = read_little(bytes, 8u);
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int valid_digest(const char *hex)
{
    return hex && strlen(hex) == 64u && strspn(hex, "0123456789abcdef") == 64u;
}

int en_v7_scored_device_start(en_v7_kws_scored_stream *s, en_v7_kws_model *m,
                               const void *pack, size_t pack_bytes,
                               const uint8_t *record, size_t record_bytes,
                               const en_v7_device_identity *device)
{
    char digest[65];
    en_v7_ctc_scored_parameters p;
    int status;
    if (s) s->magic = 0u;
    if (m) { m->magic = 0u; m->candidate_id = 0u; }
    if (!s || !m || !pack || !record || !device) return EN_V7_KWS_BAD_ARGUMENT;
    if (record_bytes != EN_V7_SCORED_BINDING_BYTES || pack_bytes != EN_V7_KWS_PACK_BYTES ||
        !valid_digest(device->binding_sha256) || !valid_digest(device->frontend_sha256) ||
        !valid_digest(device->firmware_sha256)) return EN_V7_KWS_BAD_MODEL;
    kws_sha256_memory_hex(record, record_bytes, digest);
    if (strcmp(digest, device->binding_sha256) != 0 || memcmp(record, "KWV7S001", 8u) != 0 ||
        read_little(record + 8u, 4u) != device->keyword_id ||
        memcmp(record + 108u, device->frontend_sha256, 64u) != 0 ||
        memcmp(record + 172u, device->firmware_sha256, 64u) != 0) return EN_V7_KWS_BAD_MODEL;
    kws_sha256_memory_hex(pack, pack_bytes, digest);
    if (memcmp(record + 44u, digest, 64u) != 0) return EN_V7_KWS_BAD_MODEL;
    p.min_window_frames = (uint32_t)read_little(record + 12u, 4u);
    p.max_window_frames = (uint32_t)read_little(record + 16u, 4u);
    p.cooldown_samples = read_little(record + 20u, 8u);
    p.score_threshold = read_double(record + 28u);
    p.min_complete_margin = read_double(record + 36u);
    if (en_v7_ctc_scored_validate(&p) != EN_V7_CTC_OK) return EN_V7_KWS_BAD_MODEL;
    status = en_v7_kws_model_load(m, pack, pack_bytes, device->keyword_id);
    if (status == EN_V7_KWS_OK) status = en_v7_kws_scored_init(s, m, &p);
    if (status != EN_V7_KWS_OK) { m->magic = 0u; m->candidate_id = 0u; }
    return status;
}
