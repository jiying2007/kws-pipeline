#include "temporal45.h"

void scores52(unsigned n,const float *h,const float *q,float *out) {
    temporal45 net[TEMPORAL_COUNT]={0};
    for (unsigned i=0;i<n;++i) {
        const float (*p)[5]=(const float (*)[5])(q+50*i);
        step45(net,h+512*i+384,p);
        memcpy(out+2*i,net[2].word,2*sizeof(float));
    }
}
