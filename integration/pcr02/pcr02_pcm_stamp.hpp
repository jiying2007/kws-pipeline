/* SPDX-License-Identifier: Apache-2.0
 * Optional PCR02 adapter. Only parse while the input view is alive.
 * Copy this value with the PCM and feed from the single engine owner. */
#pragma once
#include "frame_pool.h"
#include "sensor_info.pb.h"
#include "pcr02_stream.h"

namespace pcr02 {
struct PcmStamp {
    uint64_t sequence;
    uint64_t capture_ms;
};

inline bool read_pcm_stamp(const common::FrameView &view, PcmStamp &stamp) {
    if (!view.valid() || !view.data() || !view.size() || view.size() % 2 ||
        view.size() > 3072 || !view.metaInline() || !view.metaSize() ||
        view.metaSize() > common::FrameSlot::kMetaInlineCapacity)
        return false;
    proto::sensor_info::AudioFrameMeta meta;
    if (!meta.ParseFromArray(view.metaInline(), static_cast<int>(view.metaSize())) ||
        meta.sample_rate() != 16000 || meta.channels() != 1 ||
        meta.format() != proto::sensor_info::AudioFrameMeta::PCM_S16LE)
        return false;
    // pts_us is publisher wall time. Only timestamp_ms tracks captured PCM.
    stamp = {view.seq(), meta.timestamp_ms()};
    return true;
}
} // namespace pcr02
