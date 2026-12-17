/* Host reconstruction of the single worker. No deadline drops or device I/O.
 * Inputs: measured S02 primary logits, cached streaming FSMN features and
 * hard/learned verification scores for the identical PCM window. */
#define IFORD_JOINT37
#define IFORD_GATE38
#define IFORD_GATE39
#define IFORD_GATE40
#define IFORD_GATE41
#define IFORD_GATE42
#define IFORD_GATE44
#define IFORD_GATE44B
#define IFORD_GATE45
#define IFORD_GATE46
#define IFORD_GATE48
#define IFORD_GATE49
#include <math.h>
#include <string.h>
static int valid(const float *p, unsigned n) {
    for (unsigned i=0;i<n;i++) if (!isfinite(p[i])) return 0;
    return 1;
}
#include "../integration/iford/word35.h"
#include "../integration/iford/soft48.h"
#include "../integration/iford/temporal45.h"
#include "config49.h"
#include "../integration/iford/confirm49.h"
#include "classifier43.h"

static const float limits[]={.50f,.70f,.60f,.50f};
typedef int (*verify_fn)(int, float *);

/* Force a new proposal on each adjacent frame solely for training parity. */
void proposals56(int n, const float *frames, int *words) {
    word35_state state={0};
    for (int i=0;i<n;i++) {
        state.heads.proposed=0;
        joint37_evidence(&state,frames+9*i);
        words[i]=(int)state.heads.proposed;
        state.frame++;
    }
}

/* The board computes h41_secondary only for empty hard matches and K2 scans. */
static unsigned decide56(heads41 *h, unsigned mask, const float hard[2], float learned[2]) {
    float score;
    unsigned word=h42_select(mask,&h->source,hard,learned,limits,&score);
    if (word) return word;
    if (h->source==H41_SCAN) {
        mask=hard[1]>hard[0]?2:1;
#ifdef IFORD_SCAN56_CALIBRATED
        if (mask==2 && !scan56_supported(hard,learned)) return 0;
#elif !defined(IFORD_SCAN56_ABLATION)
        if (mask==2 && learned[1]<.90f) return 0;
#endif
    } else if (mask<=2 && learned[mask-1]>=fmaxf(.60f,limits[mask+1])) {
        h->source=H41_SOFT;
        return mask;
    }
    return mask<=2 && hard[mask-1]>=limits[mask+1] ? mask : 0;
}

static unsigned update56(word35_state *s, temporal45 *temporal, const float *seq,
                         const float *history, const float q[10][5]) {
    float x[512], prob[2], peak[2]={0};
    step45(temporal,history+384,q);
    memcpy(x,history,sizeof x);
    h41_mlp(x,512,cls43_0,cls43_1,cls43_2,cls43_3,cls43_4,cls43_5,prob);
    for (unsigned k=0;k<2;k++) prob[k]=sqrtf(prob[k]*seq[k]);
    unsigned k=prob[1]>prob[0];
    if (prob[k]>=(k?.70f:.60f)) return k+1;
    for (unsigned j=0;j<32;j++)
        for (unsigned w=0;w<2;w++) peak[w]=fmaxf(peak[w],s->pair44[j][w]);
    k=seq[1]>seq[0];
    if (k==(unsigned)(peak[1]>peak[0]) && peak[k]>=.25f && seq[k]>=.55f) return k+1;
    return 0;
}

/* One output row per block: final word, requested mask, verification flag,
 * base callback, extra callback, deferred chunk. */
int trace56(int n, int width, const float *frames, const int *levels,
            int count, const int *times, const float *q, const float *history,
            const float *seq, verify_fn check, int *out) {
#ifdef IFORD_GATE55
    if (width!=11) return -1;
#else
    if (width!=9) return -1;
#endif
    word35_state state={0};
    temporal45 temporal[TEMPORAL_COUNT]={0};
    heads41 *h=&state.heads;
    confirm49 confirmation={0};
    float sum[2][3]={{0}}, soft[2]={0};
    int cursor=0, retry=0, last[2]={0}, added[2]={0};
    size_t staged=0;
    for (int b=0;b<n;b++,out+=6) {
        float peak=0, score=0;
        unsigned mask=word35_step(&state,frames+2*width*b,&peak);
        unsigned request=h41_schedule(h,b,levels[b],mask || state.word,&staged);
        if (request) {mask=request; peak=-1.f;}
        unsigned word=mask && mask<=2 && peak>=limits[mask-1]?mask:0;
        out[1]=(int)mask;
        out[2]=mask && !word;
        unsigned stream=0,source=0;
        int fresh=cursor<count && b>=times[cursor];
        if (fresh && out[2] && !retry) {
            retry=1;
            fresh=0;
            out[5]=1;
        }
        if (fresh) {
            retry=0;
            const float (*chunk)[5]=(const float (*)[5])(q+50*cursor);
            step48(sum,chunk,soft);
            stream=update56(&state,temporal,seq+2*cursor,history+512*cursor,chunk);
            repeat_observe(h,0,b+1,state.pair44,seq+2*cursor);
        }
        if (out[2]) {
            float values[4]={0};
            if (check(b,values) || !valid(values,4)) return -2;
            if ((values[0] || values[1]) && !(h->source==H41_SCAN && values[1]>values[0]))
                values[2]=values[3]=0;
            check49(&confirmation,b+1,values,values+2);
            if (!values[0] && !values[1]) repeat_observe(h,1,b+1,state.pair44,values+2);
            word=decide56(h,mask,values,values+2);
        }
        if (word && !h41_accept(h,b+1,word)) word=0;
        if (word && h->source==H41_BASE) gate38_accepted(&state,word);
        out[3]=(int)word;
        if (!word && !stream && repeat_agrees(h,b+1,limits)) stream=2;
        if (fresh && !word && !stream)
            stream=rescue45(temporal,seq+2*cursor,state.pair44,limits,&source,&score);
        unsigned hit=step49(&confirmation,b+1,fresh?soft:NULL,
                            fresh?temporal[3].word:NULL,limits,&source,&score);
        if (!word && !stream) stream=hit;
        if (fresh) cursor++;
        int extra=!word && stream;
        if (!word) word=stream;
        if (word) {
            unsigned k=word-1;
            if (last[k] && b+1-last[k]<30 && (extra || added[k])) continue;
            last[k]=b+1;
            added[k]=extra;
            out[0]=(int)word;
            out[4]=extra;
        }
    }
    return count-cursor;
}
