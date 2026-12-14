#include "wake_queue.hpp"
#include <cstdio>
#include <string>
#include <thread>
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr,"line %d\n",__LINE__); return 1; } } while (0)
template<unsigned Depth>
int sweep() {
    using Q = pcr02::WakeQueueAt<Depth>;
    using R = typename Q::Result;
    unsigned char pcm[1280]{};
    for (unsigned before=0; before<=32; ++before) {
        for (unsigned after=0; after<=32; ++after) {
            Q q;
            const auto pre = before < Depth ? before : Depth;
            const auto room = pre+1 < Depth ? Depth-pre-1 : 0;
            const auto post = after < room ? after : room;
            for (unsigned i=0; i<=before+after; ++i) {
                pcm[0] = i;
                bool event = i == before;
                bool keep = i < pre || event || (i > before && i <= before+post);
                REQUIRE(q.push(1, i, pcm, sizeof pcm, event ? "wake" : "") ==
                        (keep ? R::accepted : R::full));
            }
            REQUIRE(q.peak() == pre+1+post);
            typename Q::Item out;
            for (unsigned i=0; i<=pre+post; ++i) {
                const auto index = i < pre ? i : before+i-pre;
                REQUIRE(q.take(out) && out.index == index && out.pcm[0] == index);
                REQUIRE(!std::strcmp(out.event.data(), i == pre ? "wake" : ""));
            }
            REQUIRE(q.push(1, 99, pcm, 2) == R::accepted);
            REQUIRE(q.take(out) && out.index == 99 && out.size == 2);
        }
    }
    std::printf("depth=%u bytes=%zu cases=1089\n", Depth, sizeof(Q));
    return 0;
}

int main() {
    REQUIRE(!sweep<8>() && !sweep<12>() && !sweep<16>());
    using Q = pcr02::WakeQueue;
    using R = Q::Result;
    Q queue;
    Q::Item item;
    unsigned char pcm[1280]{};
    REQUIRE(queue.push(0, 0, pcm, 2) == R::invalid);
    REQUIRE(queue.push(1, 0, pcm, 1) == R::invalid);
    REQUIRE(queue.push(1, 0, pcm, 1282) == R::invalid);
    REQUIRE(queue.push(1, 0, pcm, 2, std::string(192, 'x')) == R::invalid);
    REQUIRE(queue.push(1, 0, pcm, 2, std::string_view("a\0b", 3)) == R::invalid);
    for (unsigned round=0; round<1000; ++round) {
        for (unsigned i=0; i<8; ++i) {
            pcm[0] = i;
            REQUIRE(queue.push(1, i, pcm, 1280) == R::accepted);
        }
        REQUIRE(queue.push(1, 8, pcm, 2) == R::full);
        REQUIRE(queue.push(2, 9, pcm, 2, std::string(191, 'z')) == R::accepted);
        REQUIRE(queue.push(2, 10, pcm, 2, "next") == R::event_full);
        for (unsigned i=0; i<8; ++i) {
            REQUIRE(queue.take(item) && item.token == 1 && item.index == i);
            REQUIRE(item.pcm[0] == i && !item.event[0] && item.size == 1280);
        }
        REQUIRE(queue.take(item) && item.index == 9 && item.token == 2 && item.size == 2);
        REQUIRE(std::strlen(item.event.data()) == 191);
    }
    REQUIRE(queue.peak() == 9);
    std::memset(pcm, 0x5a, sizeof pcm);
    for (unsigned i=0; i<9; ++i)
        REQUIRE(queue.push(2, i, pcm, sizeof pcm, "prior") == R::accepted);
    for (unsigned i=0; i<9; ++i)
        REQUIRE(queue.take(item) && !std::strcmp(item.event.data(), "prior"));
    REQUIRE(queue.push(3, 11, pcm, 2) == R::accepted);
    queue.close();
    REQUIRE(queue.take(item) && item.index == 11 && !item.event[0]);
    for (size_t i=2; i<item.pcm.size(); ++i) REQUIRE(!item.pcm[i]);
    for (char byte : item.event) REQUIRE(!byte);
    REQUIRE(!queue.take(item) && queue.push(3, 12, pcm, 2) == R::closed);
    Q empty;
    bool stopped = false;
    std::thread reader([&] { stopped = !empty.take(item); });
    empty.close();
    reader.join();
    REQUIRE(stopped);
    std::printf("queue=%zu item=%zu rounds=1000\n",sizeof(Q),sizeof(item));
}
