#include "worker_stack.hpp"

static void empty() {}
static void deep() {
    volatile unsigned char test[65536];
    for (size_t i = 0; i < sizeof(test); ++i) test[i] = 1;
    if (test[0] != 1 || test[65535] != 1) std::abort();
}

int main() {
    pcr02::StackProbe worker;
    for (int i = 0; i < 2; ++i) {
        worker.start(empty);
        auto small = worker.join();
        worker.start(deep);
        auto large = worker.join();
        if (small >= 32768 || large < 65536 || large >= 98304 ||
            large - small < 49152 || worker.joinable()) return 1;
    }
}
