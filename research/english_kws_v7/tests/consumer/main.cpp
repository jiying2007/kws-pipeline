// Exercise the installed headers without a consumer-side extern "C" wrapper.
// Include low-level headers before the aggregate API to catch include order bugs.
#include "v7_ctc.h"
#include "v7_ctc_scored.h"
#include "v7_kws_stream.h"
#include "v7_kws_scored.h"
#include "v7_device_binding.h"
#include "v7_device_binding_scored.h"
#include "v7_capture_epoch.h"
#include "v7_capture_binding.h"
#ifdef EN_V7_TEST_LINUX_CAPTURE
#include "v7_scored_resource_capture.h"
#endif

static en_v7_capture_epoch capture{};
#ifdef EN_V7_TEST_LINUX_CAPTURE
static en_v7_scored_resource_capture resources{};
#endif

int main()
{
    static_assert(EN_V7_SCORED_BINDING_BYTES == 236u, "scored C ABI");
    if (en_v7_kws_model_bytes() != sizeof(en_v7_kws_model) ||
        en_v7_kws_stream_bytes() != sizeof(en_v7_kws_stream) ||
        en_v7_kws_scored_stream_bytes() != sizeof(en_v7_kws_scored_stream) ||
        en_v7_ctc_scored_state_bytes() != sizeof(en_v7_ctc_scored_state))
        return 1;
    if (en_v7_scored_capture_device_start(&capture, nullptr, nullptr, 0u,
        nullptr, 0u, nullptr, 1u) != EN_V7_KWS_BAD_ARGUMENT ||
        en_v7_capture_epoch_restart(&capture, 2u) != EN_V7_KWS_BAD_STATE)
        return 2;
#ifdef EN_V7_TEST_LINUX_CAPTURE
    uint64_t before{}, after{};
    if (en_v7_scored_resource_now(&before) != EN_V7_KWS_OK ||
        en_v7_scored_resource_start(&resources, nullptr, nullptr, 0u, nullptr,
            0u, nullptr, 1u) != EN_V7_KWS_BAD_ARGUMENT ||
        en_v7_scored_resource_retire(&resources) != EN_V7_KWS_OK ||
        en_v7_scored_resource_now(&after) != EN_V7_KWS_OK || after < before)
        return 3;
#endif
    return 0;
}
