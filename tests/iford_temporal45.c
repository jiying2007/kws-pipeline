#include "../integration/iford/temporal45.h"
#include "../integration/iford/normalizer45.h"
#include <assert.h>

void replay45(const float *q,const float *h,const float *peaks,const float *seq,
              float *output,int n) {
    temporal45 state[TEMPORAL_COUNT]={0};
    for (int i=0;i<n;i++) {
        step45(state,h+512*i+384,(const float (*)[5])(q+50*i));
        float pairs[32][2]={{peaks[2*i],peaks[2*i+1]}};
        float score=0;
        unsigned source=0;
        unsigned word=rescue45(state,seq+2*i,pairs,(float[]){.50f,.70f,.60f,.50f},&source,&score);
        memcpy(output,state[0].word,2*sizeof(float));
        memcpy(output+2,state[1].word,2*sizeof(float));
        output[4]=(float)word;
        output[5]=(float)source;
#ifdef IFORD_GATE46
        memcpy(output+6,state[2].word,2*sizeof(float));
#endif
        output+=2*TEMPORAL_COUNT+2;
    }
}

void check45(void) {
    float logits[2601],posterior[5];
    for (unsigned i=0;i<2601;i++) logits[i]=-21;
    logits[0]=logits[2093]=0;
    posterior45(logits,posterior);
    assert(posterior[0]==.5f && posterior[4]==.5f);
    logits[2600]=0;
    posterior45(logits,posterior);
    assert(fabsf(posterior[0]-1.f/3.f)<.000001f);
    temporal45 s[TEMPORAL_COUNT]={0};
    float limits[]={.5f,.7f,.6f,.5f},pairs[32][2]={{0,.9f}},score=0;
    unsigned source=0;
    s[0].word[1]=s[1].word[1]=1.f;
    assert(rescue45(s,(float[]){.757f,.05f},pairs,limits,&source,&score)==1 && source==PATH45);
    limits[2]=.8f;
    assert(!rescue45(s,(float[]){.757f,.05f},pairs,limits,&source,&score));
    assert(rescue45(s,(float[]){0,0},pairs,limits,&source,&score)==2 && source==WORD45);
    s[1].word[1]=0;
    assert(rescue45(s,(float[]){0,0},pairs,limits,&source,&score)==2 && source==PAIR45);
#ifdef IFORD_GATE46
    s[0].word[1]=0;
    s[2].word[0]=.999f;
    assert(!rescue45(s,(float[]){0,0},pairs,limits,&source,&score));
    limits[2]=.60f;
    assert(rescue45(s,(float[]){0,0},pairs,limits,&source,&score)==1 && source==WORD46);
#endif
}

#ifdef STANDALONE45
int main(void) {check45(); return 0;}
#endif
