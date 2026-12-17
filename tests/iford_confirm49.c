#include "config49.h"
#include "confirm49.h"
#include "soft48.h"
#include "temporal45.h"

/* Replay all 40 ms steps, not just the times at which the stream emits. */
void replay49(unsigned n,const float *h,const float *q,const int *t,
              const float *windows,unsigned blocks,float *pred,unsigned *hit) {
    temporal45 net[TEMPORAL_COUNT]={0};
    confirm49 c={0};
    float state[2][3]={{0}},soft[2],value=0;
    unsigned i=0;
    for(unsigned b=0;b<blocks;b++) {
        unsigned source=0;
        const float *w=windows+4*b;
        if(w[0]>=0) check49(&c,b+1,w,w+2);
        int fresh=i<n && t[i]==(int)b;
        if(fresh) {
            const float (*p)[5]=(const float (*)[5])(q+50*i);
            step45(net,h+512*i+384,p);
            step48(state,p,soft);
            memcpy(pred+2*i,net[3].word,2*sizeof(float));
            i++;
        }
        hit[b]=step49(&c,b+1,fresh?soft:NULL,fresh?net[3].word:NULL,
                      (float[]){.50f,.70f,.60f,.50f},&source,&value);
    }
}
