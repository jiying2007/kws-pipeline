#include "session_outbox.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <thread>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); std::abort(); } } while(0)
using Q = pcr02::SessionOutbox<16>;
using A = Q::Admission;
using W = Q::Write;
using Frame = std::array<unsigned char,Q::bytes>;
static_assert(sizeof(Q) <= 48*1024, "Research fixture budget");

static void pressure() {
    Q q;
    Frame frame{};
    const auto id = q.open();
    CHECK(id && !q.open() && !q.close(0));
    CHECK(q.push(0,true,frame.data(),1280) == A::closed);
    CHECK(q.push(id,true,nullptr,2) == A::invalid);
    CHECK(q.push(id,true,frame.data(),0) == A::invalid);
    CHECK(q.push(id,true,frame.data(),3) == A::invalid);
    CHECK(q.push(id,false,frame.data(),1281) == A::invalid);
    for (unsigned i=0; i<32; ++i) {
        frame.fill(i);
        CHECK(q.push(id,true,frame.data(),frame.size()) == A::accepted);
    }
    frame.fill(99);
    for (unsigned i=0; i<2160000; ++i)
        CHECK(q.push(id,true,frame.data(),frame.size()) == A::full);
    CHECK(q.push(id,false,"A",1) == A::accepted);
    CHECK(q.push(id,false,"B",1) == A::accepted);
    CHECK(q.push(id,false,"C",1) == A::full);
    auto s = q.stats();
    CHECK(s.peak == 34 && s.depth == 34 && s.full == 2160001 && s.invalid == 4);
    unsigned received = 0;
    auto writer = [&](Q::Id token, bool audio, unsigned char *p, size_t n) {
        CHECK(token == id && audio == (received<32));
        CHECK(n == (audio ? frame.size() : 1));
        auto value = audio ? received : 'A'+received-32;
        CHECK(std::all_of(p,p+n,[&](unsigned char b){ return b == value; }));
        ++received;
        return int(n);
    };
    while (q.writeOne(writer) == W::sent) {}
    CHECK(received == 34 && q.stats().sent == received && q.close(id));
}

static void switchDuringWrite(int result) {
    Q q;
    auto old = q.open();
    Frame frame{};
    frame.fill(17);
    for (int i=0;i<32;++i) CHECK(q.push(old,true,frame.data(),frame.size()) == A::accepted);
    std::mutex m;
    std::condition_variable cv;
    bool entered=false, resume=false;
    std::thread consumer([&] {
        auto rc = q.writeOne([&](Q::Id id,bool audio,unsigned char *p,size_t n) {
            CHECK(id == old && audio && n == 1280);
            std::unique_lock<std::mutex> lock(m);
            entered=true;
            cv.notify_all();
            CHECK(cv.wait_for(lock,std::chrono::seconds(5),[&]{return resume;}));
            CHECK(std::all_of(p,p+n,[](unsigned char v){return v==17;}));
            return result;
        });
        CHECK(rc == (result == 1280 ? W::sent : W::failed));
    });
    {
        std::unique_lock<std::mutex> lock(m);
        CHECK(cv.wait_for(lock,std::chrono::seconds(5),[&]{return entered;}));
    }
    CHECK(q.stats().writing && q.close(old));
    CHECK(q.stats().purged == 31 && !q.stats().depth);
    auto fresh=q.open();
    CHECK(fresh != old && !q.close(old));
    frame.fill(42);
    CHECK(q.push(old,true,frame.data(),1280) == A::closed);
    for (int i=0;i<32;++i) CHECK(q.push(fresh,true,frame.data(),1280)==A::accepted);
    auto next = [&](Q::Id id,bool audio,unsigned char *p,size_t n) {
        CHECK(id==fresh && audio && n==1280);
        CHECK(std::all_of(p,p+n,[](unsigned char v){return v==42;}));
        return int(n);
    };
    CHECK(q.writeOne(next)==W::busy);
    {
        std::lock_guard<std::mutex> lock(m);
        resume=true;
        cv.notify_all();
    }
    consumer.join();
    for (int i=0;i<32;++i) CHECK(q.writeOne(next)==W::sent);
    CHECK(q.writeOne(next)==W::empty);
    auto s=q.stats();
    CHECK(!s.writing && s.accepted==s.purged+s.failed+s.sent && s.rejected==1 && q.close(fresh));
}

int main() {
    pressure();
    for (auto rc : {-1,0,1279,1280}) switchDuringWrite(rc);
    Q q;
    for (unsigned i=0;i<4096;++i) {
        auto id=q.open();
        CHECK(id && q.push(id,false,"x",1)==A::accepted);
        CHECK(q.push(id,false,"y",1)==A::accepted);
        CHECK(q.writeOne([](auto...){return -1;})==W::failed);
        CHECK(!q.close(id) && !q.stats().depth);
    }
    auto s=q.stats();
    CHECK(s.failed==4096 && s.purged==4096 && s.accepted==8192);
    std::printf("bytes=%zu full_audio=2160000 peak=34 in_flight=4 failures=4096\n",sizeof(Q));
}
