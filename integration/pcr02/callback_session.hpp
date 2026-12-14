#pragma once
#include <cstdint>
#include <mutex>

namespace pcr02 {
// Local consumer of a synchronous detection -> post -> audio callback chain.
// Capture a token before handing off work. Never refresh it in a delayed callback.
// A failed close means the owner must defer reopening until a later successful close.
class CallbackSession {
public:
    using Token = std::uint64_t;

    Token open() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_ || generation_ == UINT64_MAX) return 0;
        return active_ = ++generation_;
    }
    Token snapshot() {
        std::lock_guard<std::mutex> lock(mutex_);
        return closing_ ? 0 : active_;
    }
    bool try_close(Token token) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!token || token != active_) return false;
        closing_ = true;
        if (busy_) return false;
        active_ = 0;
        closing_ = false;
        return true;
    }
    template<class Action>
    bool deliver(Token token, Action action) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!token || token != active_ || closing_ || busy_) return false;
            busy_ = true;
        }
        // External code runs without the mutex. A concurrent close cannot succeed
        // until this reservation is released, including on exception.
        struct Release {
            CallbackSession &session;
            ~Release() {
                std::lock_guard<std::mutex> lock(session.mutex_);
                session.busy_ = false;
            }
        } release{*this};
        action();
        return true;
    }
private:
    std::mutex mutex_;
    Token generation_{}, active_{};
    bool busy_{}, closing_{};
};
} // namespace pcr02
