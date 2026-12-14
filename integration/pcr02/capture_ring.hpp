#pragma once
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace pcr02 {
// Research transport for 40 ms mono PCM16 at 16 kHz. Single consumer.
// The owner must fence capture callbacks across sessions and join before destruction.
class CaptureRing {
public:
    using Frame = std::array<unsigned char, 1280>;
    using Session = std::uint64_t;
    struct Item { Session session; Frame pcm; };
    struct Stats { size_t peak{}, full{}, flushed{}, stale{}, invalid{}, accepted{}, delivered{}; };

    Session begin() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_ || active_ || generation_ == UINT64_MAX) return 0;
        active_ = ++generation_;
        return active_;
    }
    void end(Session session) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_ == session) reset();
    }
    bool push(Session session, const void *pcm, size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!session || session != active_ || !pcm || bytes != frames_[0].size()) {
            ++stats_.invalid;
            return false;
        }
        if (count_ == frames_.size()) {
            ++stats_.full;
            return false;
        }
        std::memcpy(frames_[(head_ + count_) % frames_.size()].data(), pcm, bytes);
        if (++count_ > stats_.peak) stats_.peak = count_;
        ++stats_.accepted;
        ready_.notify_one();
        return true;
    }
    bool take(Item &item) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return count_ || closed_; });
        if (!count_) return false;
        item = {active_, frames_[head_]};
        head_ = (head_ + 1) % frames_.size();
        --count_;
        return true;
    }
    // Only a bounded local handoff here. No network, waits or reentry.
    template<class Commit>
    bool commit(const Item &item, Commit handoff) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!item.session || item.session != active_) {
            ++stats_.stale;
            return false;
        }
        handoff(item.session, item.pcm);
        ++stats_.delivered;
        return true;
    }
    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        reset();
        ready_.notify_all();
    }
    Stats stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        return stats_;
    }
private:
    void reset() {
        stats_.flushed += count_;
        count_ = head_ = active_ = 0;
    }
    std::mutex mutex_;
    std::condition_variable ready_;
    std::array<Frame, 32> frames_;
    size_t head_{}, count_{};
    Session active_{}, generation_{};
    bool closed_{};
    Stats stats_{};
};
} // namespace pcr02
