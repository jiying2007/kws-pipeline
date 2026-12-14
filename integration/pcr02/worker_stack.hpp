#pragma once
// Isolated Linux experiment only. Never inspect a live thread's stack.
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <system_error>

namespace pcr02 {
class StackProbe {
    static constexpr size_t bytes = 512 * 1024;
    pthread_t thread_{};
    unsigned char *base_{};
    size_t page_{};
    uintptr_t marker_{};
    void (*work_)(){};
    unsigned char fill_ = 0xa5;

    static void *entry(void *arg) {
        auto &self = *static_cast<StackProbe *>(arg);
        volatile unsigned char mark = 1;
        self.marker_ = reinterpret_cast<uintptr_t>(&mark);
        self.work_();
        return nullptr;
    }
    void release() {
        if (munmap(base_, bytes + 2 * page_)) std::abort();
        base_ = nullptr;
    }
public:
    StackProbe() = default;
    StackProbe(const StackProbe &) = delete;
    StackProbe &operator=(const StackProbe &) = delete;
    ~StackProbe() { if (joinable()) std::abort(); }
    bool joinable() const { return base_ != nullptr; }
    void start(void (*work)()) {
        if (joinable() || !work) std::abort();
        long page = sysconf(_SC_PAGESIZE);
        if (page <= 0 || bytes % static_cast<size_t>(page)) std::abort();
        page_ = static_cast<size_t>(page);
        // Linux pthread teardown can issue MADV_DONTNEED. An anonymous
        // shared mapping preserves the contents across that page discard.
        void *mem = mmap(nullptr, bytes + 2 * page_, PROT_NONE,
                         MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) throw std::system_error(errno, std::generic_category());
        base_ = static_cast<unsigned char *>(mem);
        auto *stack = base_ + page_;
        if (mprotect(stack, bytes, PROT_READ | PROT_WRITE)) {
            int error = errno;
            release();
            throw std::system_error(error, std::generic_category());
        }
        std::memset(stack, fill_, bytes);
        work_ = work;
        pthread_attr_t attr;
        int error = pthread_attr_init(&attr);
        if (!error) {
            error = pthread_attr_setstack(&attr, stack, bytes);
            if (!error) error = pthread_create(&thread_, &attr, entry, this);
            pthread_attr_destroy(&attr);
        }
        if (error) {
            release();
            throw std::system_error(error, std::generic_category());
        }
    }
    size_t join() {
        if (!joinable() || pthread_join(thread_, nullptr)) std::abort();
        const auto *stack = base_ + page_;
        const auto top = reinterpret_cast<uintptr_t>(stack + bytes);
        if (marker_ >= top || marker_ < top - bytes / 2) std::abort();
        size_t first = 0;
        while (first < bytes && stack[first] == fill_) ++first;
        if (!first || bytes - first < top - marker_) {
            std::fprintf(stderr, "Stack watermark invalid after thread teardown\n");
            std::abort();
        }
        std::fprintf(stderr, "worker_stack=%zu written=%zu entry=%zu fill=%u\n",
                     bytes, bytes-first, static_cast<size_t>(top-marker_), unsigned(fill_));
        release();
        fill_ ^= 0xff;
        return bytes - first;
    }
};
} // namespace pcr02
