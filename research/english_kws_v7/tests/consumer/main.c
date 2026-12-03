#include "v7_device_binding.h"

_Static_assert(EN_V7_BINDING_BYTES == 220u, "V7 device binding ABI");

/* Keep the device entry point linked even in optimized consumer builds.
 * Only its address is read: no model is loaded and no audio is processed. */
static int (*volatile device_start_entry)(
    en_v7_kws_stream *, en_v7_kws_model *, const void *, size_t,
    const uint8_t *, size_t, const en_v7_device_identity *) = en_v7_device_start;

int main(void) {
    if (device_start_entry == NULL) {
        return 1;
    }
    if (en_v7_kws_model_bytes() != sizeof(en_v7_kws_model) ||
        en_v7_kws_stream_bytes() != sizeof(en_v7_kws_stream)) {
        return 2;
    }
    return 0;
}
