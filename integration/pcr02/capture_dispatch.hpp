#pragma once
#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>

namespace pcr02 {
// One SHM producer, one worker. Lifecycle calls are serialized by the owner.
// The queue lock never spans an upload or a wait on the callback owner.
class CaptureDispatch {
public:
    static constexpr size_t slots = 32, capacity = 1280 * slots, max_payload = 3072;
    struct Stats {
        size_t accepted{}, full{}, invalid{}, flushed{}, peak{}, bytes_peak{}, finished{};
    };
    struct Stamp {
        uint64_t generation;
        uint64_t producer_seq;   // Packet identity, not a sample offset.
        bool overflow_before;    // At least one valid offer was rejected since the previous enqueue.
    };
    ~CaptureDispatch() { close(); }

    template<class Sink>
    void open(Sink sink) {
        open_worker<false>(std::move(sink));
    }

    // A continuity-sensitive consumer must check current(stamp.generation)
    // at its existing delivery fence. Overflow indicates unknown-length loss;
    // packet sequence and byte lengths do not establish a sample coordinate.
    template<class Sink>
    void open_stamped(Sink sink) {
        open_worker<true>(std::move(sink));
    }
    void begin(uint64_t floor) {
        std::lock_guard<std::mutex> lock(mutex_);
        discard();
        floor_ = floor;
        active_ = !closing_ && worker_.joinable() && generation_ != UINT64_MAX;
        if (active_) ++generation_;
    }
    void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        active_ = false;
        discard();
    }
    // Caller holds its callback mutex. Invalidate any item waiting on it.
    void replace() {
        std::lock_guard<std::mutex> lock(mutex_);
        discard();
        if (!active_) return;
        if (generation_ == UINT64_MAX) active_ = false;
        else ++generation_;
    }
    bool current(uint64_t id) {
        std::lock_guard<std::mutex> lock(mutex_);
        return active_ && id == generation_;
    }
    bool offer(uint64_t seq, const void *pcm, size_t n) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!active_ || seq <= floor_ || !pcm || !n || n > max_payload) {
            ++stats_.invalid;
            return false;
        }
        if (count_ == slots || n > capacity - used_) {
            ++stats_.full;
            pending_overflow_ = true;
            return false;
        }
        auto src = static_cast<const unsigned char *>(pcm);
        const auto start = (head_ + used_) % capacity;
        const auto part = std::min(n, capacity - start);
        std::memcpy(bytes_.data() + start, src, part);
        std::memcpy(bytes_.data(), src + part, n - part);
        const auto slot = (first_ + count_) % slots;
        lengths_[slot] = n;
        producer_seqs_[slot] = seq;
        overflow_before_[slot] = pending_overflow_;
        pending_overflow_ = false;
        used_ += n;
        ++count_;
        ++stats_.accepted;
        stats_.peak = std::max(stats_.peak, count_);
        stats_.bytes_peak = std::max(stats_.bytes_peak, used_);
        ready_.notify_one();
        return true;
    }
    // Join from the lifecycle owner only. An admitted send may still finish.
    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            active_ = false;
            closing_ = true;
            discard();
            ready_.notify_one();
        }
        if (worker_.joinable()) worker_.join();
    }
    Stats stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        return stats_;
    }
private:
    template<bool Stamped, class Sink>
    void open_worker(Sink &&sink) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (worker_.joinable()) return;
        closing_ = false;
        stats_ = {};
        worker_ = std::thread([this, sink = std::move(sink)]() mutable {
            std::array<unsigned char, max_payload> copy;
            for (;;) {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [this] { return closing_ || count_; });
                if (closing_) return;
                const Stamp stamp{generation_, producer_seqs_[first_], overflow_before_[first_]};
                const auto n = lengths_[first_];
                const auto part = std::min(n, capacity - head_);
                std::memcpy(copy.data(), bytes_.data() + head_, part);
                std::memcpy(copy.data() + part, bytes_.data(), n - part);
                first_ = (first_ + 1) % slots;
                head_ = (head_ + n) % capacity;
                used_ -= n;
                --count_;
                lock.unlock();
                if constexpr (Stamped) sink(stamp, copy.data(), n);
                else std::as_const(sink)(stamp.generation, copy.data(), n);
                lock.lock();
                ++stats_.finished;
            }
        });
    }
    void discard() {
        stats_.flushed += count_;
        head_ = used_ = count_ = first_ = 0;
        pending_overflow_ = false;
    }
    std::mutex mutex_;
    std::condition_variable ready_;
    std::thread worker_;
    std::array<unsigned char, capacity> bytes_;
    std::array<size_t, slots> lengths_;
    std::array<uint64_t, slots> producer_seqs_;
    std::array<bool, slots> overflow_before_;
    Stats stats_{};
    size_t head_{}, used_{}, count_{}, first_{};
    uint64_t generation_{}, floor_{};
    bool active_{}, closing_{true}, pending_overflow_{};
};
} // namespace pcr02
