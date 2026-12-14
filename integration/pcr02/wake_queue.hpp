#pragma once
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string_view>

namespace pcr02 {
// One PCM worker, one consumer. Reserve one slot for a frame carrying a wake.
// Consumer rechecks the session token at delivery and handles gaps explicitly.
template<unsigned Depth>
class WakeQueueAt {
    static_assert(Depth > 0 && Depth < 65536, "Invalid ordinary frame count");
public:
    struct Item {
        std::uint64_t token{}, index{};
        unsigned size{};
        std::array<unsigned char, 1280> pcm{};
        std::array<char, 192> event{};
    };
    enum class Result { accepted, full, event_full, invalid, closed };
    Result push(std::uint64_t token, std::uint64_t index, const void *pcm,
                unsigned bytes, std::string_view event = {}) {
        if (!token || !pcm || !bytes || bytes%2 || bytes > 1280 ||
            event.size() >= 192 || event.find('\0') != std::string_view::npos)
            return Result::invalid;
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) return Result::closed;
        if (event.empty() && count_ >= slots_.size()-1) return Result::full;
        if (count_ == slots_.size()) return Result::event_full;
        auto &item = slots_[(head_+count_)%slots_.size()];
        item.token = token;
        item.index = index;
        item.size = bytes;
        std::memcpy(item.pcm.data(), pcm, bytes);
        // take() copies the entire item. A short frame must not expose the prior slot.
        if (bytes < item.pcm.size())
            std::memset(item.pcm.data()+bytes, 0, item.pcm.size()-bytes);
        if (!event.empty()) std::memcpy(item.event.data(), event.data(), event.size());
        std::memset(item.event.data()+event.size(), 0, item.event.size()-event.size());
        if (++count_ > peak_) peak_ = count_;
        ready_.notify_one();
        return Result::accepted;
    }
    bool take(Item &out) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return count_ || closed_; });
        if (!count_) return false;
        out = slots_[head_];
        head_ = (head_+1)%slots_.size();
        --count_;
        return true;
    }
    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        ready_.notify_all();
    }
    unsigned peak() {
        std::lock_guard<std::mutex> lock(mutex_);
        return peak_;
    }
private:
    std::array<Item, Depth+1> slots_{};
    unsigned head_{}, count_{}, peak_{};
    bool closed_{};
    std::mutex mutex_;
    std::condition_variable ready_;
};
using WakeQueue = WakeQueueAt<8>;
} // namespace pcr02
