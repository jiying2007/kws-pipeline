#pragma once
#include <array>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <mutex>

namespace pcr02 {
// Only disposable connection-scoped messages. Durable command results need
// separate acknowledgement policy. One writer owns the transport lifetime.
template<std::size_t Prefix>
class SessionOutbox {
public:
    using Id = std::uint64_t;
    static constexpr std::size_t bytes = 1280, audioLimit = 32, slots = audioLimit + 2;
    enum class Admission { accepted, closed, invalid, full };
    enum class Write { empty, busy, sent, failed };
    struct Stats {
        std::size_t depth{}, peak{}, accepted{}, rejected{}, invalid{}, full{}, purged{}, sent{}, failed{};
        bool writing{};
    };
    Id open() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_ || last_ == UINT64_MAX) return 0;
        return active_ = ++last_;
    }
    bool close(Id id) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!id || id != active_) return false;
        clear();
        return true;
    }
    Admission push(Id id, bool audio, const void *data, std::size_t size) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!id || id != active_) {
            ++stats_.rejected;
            return Admission::closed;
        }
        if (!data || !size || size > bytes || (audio && size%2)) {
            ++stats_.invalid;
            return Admission::invalid;
        }
        if (stats_.depth >= (audio ? audioLimit : slots)) {
            ++stats_.full;
            return Admission::full;
        }
        auto &item = queue_[(head_+stats_.depth)%slots];
        item.audio = audio;
        item.size = size;
        std::memcpy(item.payload.data(),data,size);
        ++stats_.accepted;
        if (++stats_.depth > stats_.peak) stats_.peak = stats_.depth;
        return Admission::accepted;
    }
    // A write admitted here can finish after close. Neither its buffer nor
    // its return code can mutate an item belonging to a later connection.
    template<class Writer>
    Write writeOne(Writer writer) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (stats_.writing) return Write::busy;
        if (!stats_.depth) return Write::empty;
        auto &item = queue_[head_];
        const auto id = active_;
        const auto n = item.size;
        const bool audio = item.audio;
        auto data = buffer_.data()+Prefix;
        std::memcpy(data,item.payload.data(),n);
        head_ = (head_+1)%slots;
        --stats_.depth;
        stats_.writing = true;
        lock.unlock();
        int rc;
        try {
            rc = writer(id,audio,data,n);
        } catch (...) {
            lock.lock();
            failure(id);
            throw;
        }
        lock.lock();
        if (rc < 0 || static_cast<std::size_t>(rc) != n) {
            failure(id);
            return Write::failed;
        }
        stats_.writing = false;
        ++stats_.sent;
        return Write::sent;
    }
    Stats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return stats_;
    }
private:
    void clear() {
        stats_.purged += stats_.depth;
        head_ = stats_.depth = 0;
        active_ = 0;
    }
    void failure(Id id) {
        stats_.writing = false;
        ++stats_.failed;
        if (active_ == id) clear();
    }
    struct Item {
        std::array<unsigned char,bytes> payload;
        std::size_t size;
        bool audio;
    };
    mutable std::mutex mutex_;
    Id last_{}, active_{};
    std::size_t head_{};
    Stats stats_;
    std::array<Item,slots> queue_{};
    std::array<unsigned char,Prefix+bytes> buffer_{};
};
} // namespace pcr02
