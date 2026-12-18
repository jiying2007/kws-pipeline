#include "v7_device_binding.h"
#include "v7_device_binding_scored.h"
#include "v7_capture_binding.h"
#ifdef EN_V7_TEST_LINUX_CAPTURE
#include "v7_scored_resource_capture.h"
#endif

_Static_assert(EN_V7_BINDING_BYTES == 220u, "V7 device binding ABI");
_Static_assert(EN_V7_SCORED_BINDING_BYTES == 236u, "V7 scored device binding ABI");

/* Keep the device entry point linked even in optimized consumer builds.
 * Only its address is read: no model is loaded and no audio is processed. */
static int (*volatile device_start_entry)(
    en_v7_kws_stream *, en_v7_kws_model *, const void *, size_t,
    const uint8_t *, size_t, const en_v7_device_identity *) = en_v7_device_start;
static int (*volatile scored_device_start_entry)(
    en_v7_kws_scored_stream *, en_v7_kws_model *, const void *, size_t,
    const uint8_t *, size_t, const en_v7_device_identity *) = en_v7_scored_device_start;

static en_v7_capture_epoch capture;

int main(void) {
    if (en_v7_scored_capture_device_start(&capture, NULL, NULL, 0u, NULL, 0u, NULL, 1u)
        != EN_V7_KWS_BAD_ARGUMENT || en_v7_capture_epoch_restart(&capture, 2u)
        != EN_V7_KWS_BAD_STATE) {
        return 3;
    }
    if (device_start_entry == NULL || scored_device_start_entry == NULL) {
        return 1;
    }
    if (en_v7_kws_model_bytes() != sizeof(en_v7_kws_model) ||
        en_v7_kws_stream_bytes() != sizeof(en_v7_kws_stream) ||
        en_v7_kws_scored_stream_bytes() != sizeof(en_v7_kws_scored_stream) ||
        en_v7_ctc_scored_state_bytes() != sizeof(en_v7_ctc_scored_state)) {
        return 2;
    }
#ifdef EN_V7_TEST_LINUX_CAPTURE
    uint64_t stamp;
    if (en_v7_scored_resource_now(&stamp) != EN_V7_KWS_OK) {
        return 4;
    }
#endif
    return 0;
}
