#pragma once
#include "observer.h"
#include "../pcr02/pcr02_pcm_stamp.hpp"
#include <time.h>

// timestamp_ms belongs to the capture clock. Only the monotonic receipt
// timestamp can be compared to the consumer clock, excluding upstream delay.
inline int observe_pcm_at(observer *q, const common::FrameView &view, uint64_t receipt_ns) {
    pcr02::PcmStamp stamp{};
    if (!receipt_ns || !pcr02::read_pcm_stamp(view, stamp)) {
        obs_cut(q);
        return -1;
    }
    return obs_send(q, {stamp.sequence, stamp.capture_ms, receipt_ns, 0, 0, 0, receipt_ns},
                    view.data(), view.size());
}

inline int observe_pcm(observer *q, const common::FrameView &view) {
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        obs_cut(q);
        return -1;
    }
    return observe_pcm_at(q, view, uint64_t(now.tv_sec)*1000000000 + now.tv_nsec);
}
