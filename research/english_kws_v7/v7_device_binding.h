#ifndef EN_V7_DEVICE_BINDING_H
#define EN_V7_DEVICE_BINDING_H

#include "v7_kws_stream.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Frozen G5/BSP provisioned record, little endian, with no padding:
 * magic "KWV7BND1", u32 keyword ID, u64 token gap, u64 cooldown,
 * then 3 x 64 lowercase hex ASCII: pack, product frontend/AFE, firmware.
 * The BSP pins the record digest independently of the model package.
 * The active frontend and firmware identities come from the running device.
 * Do not derive the expected identities from the package being checked.
 */
#define EN_V7_BINDING_BYTES 220u

typedef struct {
    uint32_t keyword_id;
    const char *binding_sha256;
    const char *frontend_sha256;
    const char *firmware_sha256;
} en_v7_device_identity;

int en_v7_device_start(en_v7_kws_stream *stream, en_v7_kws_model *model,
                       const void *pack, size_t pack_bytes,
                       const uint8_t *binding, size_t binding_bytes,
                       const en_v7_device_identity *device);

#ifdef __cplusplus
}
#endif

#endif
