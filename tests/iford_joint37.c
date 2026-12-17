/* Feed full continuous streams to the actual 40 ms C decoder. */
#include "../integration/iford/word35.h"
void replay37(const float *scores, unsigned n, unsigned *events, float *peaks) {
    word35_state s = {0};
    for (unsigned i=0;i<n;++i)
        events[i]=word35_step(&s,scores+18*i,peaks+i);
}
#ifdef IFORD_GATE38
void replay38(const float *scores,unsigned n,const unsigned *accepted,unsigned *events,float *peaks) {
    word35_state s={0};
    for (unsigned i=0;i<n;++i) {
        events[i]=word35_step(&s,scores+18*i,peaks+i);
        if (events[i] && accepted[i]==events[i]) gate38_accepted(&s,events[i]);
    }
}
#endif
