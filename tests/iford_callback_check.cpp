#include "wakeup_test.cpp"
#include <cassert>
/* No SHM subscription is constructed for this isolated callback test. */
extern "C" void __wrap__ZN6common13ShmSubscriberD1Ev(void *) { std::abort(); }
static int called;
static void capture(const char *json) {
    assert(std::strstr(json, called ? "\"confidence\":0.731059" : "\"confidence\":0.812500"));
    assert(std::strstr(json, called ? "小窝小窝" : "你好小窝"));
    assert(std::strstr(json, called ? "\"slot\":0" : "\"slot\":1"));
    ++called;
}
int main() {
    running=true;
    detected.store(capture);
    pcr02_hit a{1,1,"你好小窝",.8125f,640};
    pcr02_hit b{2,0,"小窝小窝",.7310586f,1280};
    hit(nullptr,&a);
    hit(nullptr,&b);
    ++generation;
    hit(nullptr,&a);
    assert(called==2 && staleHits==1);
    std::puts("callback JSON OK");
    std::fflush(stdout);
    return 0;
}
