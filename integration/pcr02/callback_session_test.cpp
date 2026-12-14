#include "callback_session.hpp"
#include <atomic>
#include <cstdio>
#include <thread>
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d\n", __LINE__); return 1; } } while (0)

int main() {
    pcr02::CallbackSession sink;
    unsigned delivered = 0;
    auto count = [&] { ++delivered; };
    REQUIRE(!sink.snapshot() && !sink.try_close(0) && !sink.deliver(0, count));
    for (unsigned i = 0; i < 2000; ++i) {
        auto old = sink.open();
        REQUIRE(old && !sink.open() && sink.try_close(old));
        auto current = sink.open();
        REQUIRE(current > old && !sink.try_close(old) && !sink.deliver(old, count));
        REQUIRE(sink.deliver(current, count) && sink.try_close(current));
    }
    REQUIRE(delivered == 2000);
    auto token = sink.open();
    std::atomic<bool> entered{false}, released{false};
    bool accepted = false;
    std::thread worker([&] {
        accepted = sink.deliver(token, [&] {
            entered = true;
            while (!released.load()) std::this_thread::yield();
        });
    });
    while (!entered.load()) std::this_thread::yield();
    const bool deferred = !sink.try_close(token) && !sink.snapshot() &&
                          !sink.open() && !sink.deliver(token, count);
    released = true;
    worker.join();
    REQUIRE(deferred && accepted && !sink.deliver(token, count));
    REQUIRE(sink.try_close(token));
    token = sink.open();
    bool nested = true;
    REQUIRE(sink.deliver(token, [&] { nested = sink.try_close(token); }));
    REQUIRE(!nested && sink.try_close(token));
    token = sink.open();
    try {
        sink.deliver(token, [] { throw 42; });
        return 1;
    } catch (int value) { REQUIRE(value == 42); }
    REQUIRE(sink.try_close(token) && delivered == 2000);
    std::printf("cycles=2000 bytes=%zu\n", sizeof sink);
}
