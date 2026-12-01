#include "v7_device_binding.h"
#include "../../tools/sha256.h"

#include <string.h>

static uint64_t read_little(const uint8_t *bytes, size_t count)
{
    uint64_t value = 0;
    while (count > 0u) value = (value << 8u) | bytes[--count];
    return value;
}

static int valid_digest(const char *hex)
{
    return hex != NULL && strlen(hex) == 64u &&
           strspn(hex, "0123456789abcdef") == 64u;
}

int en_v7_device_start(en_v7_kws_stream *stream, en_v7_kws_model *model,
                       const void *pack, size_t pack_bytes,
                       const uint8_t *binding, size_t binding_bytes,
                       const en_v7_device_identity *device)
{
    char digest[65];
    int status;

    if (stream) stream->magic = 0u;
    if (model) {
        model->magic = 0u;
        model->candidate_id = 0u;
    }
    if (!stream || !model || !binding || !pack || !device) return EN_V7_KWS_BAD_ARGUMENT;
    if (binding_bytes != EN_V7_BINDING_BYTES || pack_bytes != EN_V7_KWS_PACK_BYTES ||
        !valid_digest(device->binding_sha256) || !valid_digest(device->frontend_sha256) ||
        !valid_digest(device->firmware_sha256)) return EN_V7_KWS_BAD_MODEL;
    kws_sha256_memory_hex(binding, binding_bytes, digest);
    if (strcmp(digest, device->binding_sha256) != 0 ||
        memcmp(binding, "KWV7BND1", 8u) != 0 ||
        read_little(binding + 8u, 4u) != device->keyword_id ||
        memcmp(binding + 92u, device->frontend_sha256, 64u) != 0 ||
        memcmp(binding + 156u, device->firmware_sha256, 64u) != 0)
        return EN_V7_KWS_BAD_MODEL;
    kws_sha256_memory_hex(pack, pack_bytes, digest);
    if (memcmp(binding + 28u, digest, 64u) != 0) return EN_V7_KWS_BAD_MODEL;
    status = en_v7_kws_model_load(model, pack, pack_bytes, device->keyword_id);
    if (status != EN_V7_KWS_OK) return status;
    status = en_v7_kws_stream_init(stream, model, read_little(binding + 12u, 8u),
                                    read_little(binding + 20u, 8u));
    if (status != EN_V7_KWS_OK) {
        model->magic = 0u;
        model->candidate_id = 0u;
    }
    return status;
}
