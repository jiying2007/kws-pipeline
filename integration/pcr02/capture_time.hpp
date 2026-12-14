#pragma once
#include "capture_boundary.hpp"
#include "pcr02_pcm_stamp.hpp"

namespace pcr02 {
// Caller supplies the session cut and receive time in the same monotonic
// domain as the AI packet PTS. Never use the publication wall clock.
class CaptureTime {
public:
    explicit CaptureTime(common::FramePool &pool) : boundary_(pool) {}
    bool resume(CaptureRing::Session id, std::uint64_t cut_ms) {
        std::lock_guard<std::mutex> lock(mutex_);
        cut_ = cut_ms;
        if (!id || !cut_ms) {
            boundary_.pause();
            return false;
        }
        boundary_.resume(id);
        return true;
    }
    void pause() {
        std::lock_guard<std::mutex> lock(mutex_);
        cut_ = 0;
        boundary_.pause();
    }
    bool offer(const common::FrameView &view, CaptureRing &queue, std::uint64_t now_ms) {
        PcmStamp stamp{};
        if (!read_pcm_stamp(view, stamp)) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        // Timestamp is truncated to ms. Same-tick ordering is ambiguous.
        return cut_ && stamp.capture_ms > cut_ && stamp.capture_ms <= now_ms &&
               boundary_.offer(view, queue);
    }
private:
    CaptureBoundary boundary_;
    std::mutex mutex_;
    std::uint64_t cut_{};
};
} // namespace pcr02
