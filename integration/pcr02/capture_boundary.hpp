#pragma once
#include "frame_pool.h"
#include "capture_ring.hpp"
#include <mutex>

namespace pcr02 {
// One persistent subscriber, same pool for its entire lifetime.
// Boundary is publisher commit, not the hardware capture timestamp.
class CaptureBoundary {
public:
    explicit CaptureBoundary(common::FramePool &pool) : pool_(pool) {}
    std::uint64_t resume(CaptureRing::Session session) {
        std::lock_guard<std::mutex> lock(mutex_);
        // Paired temporary registration samples the committed sequence under
        // the publisher's lock. Release only its own reservations.
        floor_ = pool_.attachSubscriber();
        pool_.unsubscribe(floor_);
        session_ = session;
        return floor_;
    }
    void pause() {
        std::lock_guard<std::mutex> lock(mutex_);
        session_ = 0;
    }
    bool offer(const common::FrameView &view, CaptureRing &queue) {
        std::lock_guard<std::mutex> lock(mutex_);
        return session_ && view.valid() && view.seq() > floor_ &&
               queue.push(session_, view.data(), view.size());
    }
private:
    common::FramePool &pool_;
    std::mutex mutex_;
    std::uint64_t floor_{};
    CaptureRing::Session session_{};
};
} // namespace pcr02
