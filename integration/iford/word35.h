/* Research-only, frame-aligned whole-word proposals for the existing worker. */
#pragma once
#include <math.h>
#include <stdint.h>
#if defined(IFORD_GATE56) && !defined(IFORD_GATE55)
#error Gate56 needs the independent word scores of Gate55
#endif
#ifdef IFORD_GATE41
#ifndef IFORD_GATE40
#error Gate41 requires Gate40
#endif
#include "heads41.h"
#endif
#if defined(IFORD_GATE40) && !defined(IFORD_GATE39)
#error Gate40 requires the gate39 scheduler
#endif
#if defined(IFORD_GATE39) && !defined(IFORD_GATE38)
#error Gate39 requires the gate38 weights
#endif
#ifdef IFORD_GATE38
#ifndef IFORD_JOINT37
#error Gate38 requires the joint candidate scheduler
#endif
#include "gate38_weights.h"
#ifdef IFORD_GATE39
#define GATE39_LOGIT (-0.4054651081f) /* log(0.40/0.60) */
#define RECHECK_BLOCKS 30
#else
#define RECHECK_BLOCKS 25
#endif
#endif
typedef struct {
#ifdef IFORD_GATE41
    heads41 heads;
#endif
    uint64_t frame, ready, due;
    unsigned previous, word;
    float previous_p, peak;
#ifdef IFORD_GATE55
    float independent_previous[2];
#endif
#ifdef IFORD_JOINT37
    float path[2][4], prior[2];
    uint64_t weak_ready, primary_until;
    unsigned weak;
#ifdef IFORD_GATE38
    float recent[6][2];
    uint64_t verify_until[2];
#ifdef IFORD_GATE39
    float pair_max[2], gate_max[2];
#ifdef IFORD_GATE44
    float pair44[32][2];
#endif
    unsigned primary_count, rescue_count, recheck_count;
    unsigned input_peak, input_clips, block_mean_max;
#ifdef IFORD_GATE40
    uint64_t replace_until;
    unsigned provisional;
#endif
#endif
#endif
#endif
} word35_state;

#ifdef IFORD_GATE39
/* Track the actual NPU input, independently of the inactive R1 quiet gate. */
static inline void gate_input(word35_state *s, int16_t sample, unsigned *sum) {
    unsigned magnitude = sample < 0 ? -(int)sample : sample;
    *sum += magnitude;
    if (magnitude > s->input_peak) s->input_peak = magnitude;
    s->input_clips += sample == INT16_MIN || sample == INT16_MAX;
}
#endif

#ifdef IFORD_GATE38
/* A primary trailing a verified rescue may be an echo of the same word.
 * Keep listening and require a fresh verifier match for that word only. */
static inline void gate38_accepted(word35_state *s, unsigned word) {
    if (s->weak && word>=1 && word<=2) s->verify_until[word-1]=s->due+RECHECK_BLOCKS;
}
#endif

#ifdef IFORD_JOINT37
/* Descend through each path so repeated syllables need separate frames. */
static inline unsigned joint37_evidence(word35_state *s, const float *row) {
    static const unsigned ids[2][4]={{1,2,3,4},{3,4,3,4}};
    float p[9];
#ifdef IFORD_GATE38
    float best=GATE38_LOGIT, features[2][3];
#ifdef IFORD_GATE39
#ifdef IFORD_GATE40
    best=-0.6190392084f; /* log(.35/.65), only for a winning K1 */
#else
    best=GATE39_LOGIT;
#endif
#endif
#else
    float best=0.17f*0.17f;
#endif
    unsigned word=0;
    for (int lo=0;lo<9;lo+=3) {
        int hi=lo ? 9 : 3;
        float m=row[lo], sum=0;
        for (int i=lo+1;i<hi;++i) m=fmaxf(m,row[i]);
        for (int i=lo;i<hi;++i) sum+=(p[i]=expf(row[i]-m));
        for (int i=lo;i<hi;++i) p[i]/=sum;
        if (lo) break;
    }
    for (unsigned k=0;k<2;++k) {
        float *v=s->path[k];
        for (int i=3;i>=0;--i) {
            float advance=(i ? v[i-1] : 1.f)*p[3+ids[k][i]];
            v[i]=fmaxf(advance,v[i]*p[3]*0.9875778f);
        }
#ifdef IFORD_GATE38
        s->recent[s->frame%6][k]=p[1+k];
        float sum=0.f;
        for (unsigned j=0;j<6;++j) sum+=s->recent[j][k];
        features[k][0]=fminf(s->prior[k],p[1+k]);
        features[k][1]=sum/6.f;
        features[k][2]=sqrtf(sqrtf(v[3]));
        s->prior[k]=p[1+k];
    }
    if (!s->frame) return 0;
#ifdef IFORD_GATE41
    h41_primary(&s->heads,s->frame,p+4,features,.35f);
#endif
    for (unsigned k=0;k<2;++k) {
        const float *a=gate38_weights[k], *x=features[k], *other=features[1-k];
        float support=a[0]*x[0]+a[1]*x[1]+a[2]*x[2]+a[3]*sqrtf(x[0]*x[2])+
                      a[4]*other[0]+a[5]*other[2]+a[6];
#ifdef IFORD_GATE39
        if (x[0]>s->pair_max[k]) s->pair_max[k]=x[0];
#ifdef IFORD_GATE44
        s->pair44[s->frame%32][k]=x[0];
#endif
        if (s->frame==1 || s->frame%150==0 || support>s->gate_max[k]) s->gate_max[k]=support;
#endif
#else
        float support=sqrtf(sqrtf(v[3]))*fminf(s->prior[k],p[1+k]);
        s->prior[k]=p[1+k];
#endif
        if (support>best || (!word && support==best)) {
            best=support;
            word=k+1;
        }
    }
#ifdef IFORD_GATE40
    if (word==2 && best<GATE39_LOGIT) return 0;
    s->provisional=word && best<GATE39_LOGIT;
#endif
    return word;
}
#endif

/* Process both 20 ms frames before deciding on this 40 ms block. */
#ifdef IFORD_GATE55
static inline unsigned pair55(word35_state *s, const float *row, float *score) {
    unsigned chosen=0;
    for (unsigned k=1;k<=2;k++) {
        float a=row[8+k], b=row[3-k];
        float p=0.f;
        if (a>row[0] && (k==1 ? a>b : a>=b))
            p=1.f/(1.f+expf(row[0]-a)+expf(b-a));
        float value=fminf(p,s->independent_previous[k-1]);
        s->independent_previous[k-1]=p;
#ifdef IFORD_GATE56
        /* Let uncertain repeats reach the existing verifier. Do not change direct limits. */
        if (value>=.50f) {
#else
        if (value>=(k==1 ? .50f : .70f)) {
#endif
            chosen=k;
            *score=value;
        }
    }
    return chosen;
}
#endif
static inline unsigned word35_step(word35_state *s, const float *logits, float *peak) {
    for (unsigned j=0;j<2;++j,++s->frame) {
#ifdef IFORD_GATE55
        const float *row = logits+11*j;
#else
        const float *row = logits+9*j;
#endif
#ifdef IFORD_JOINT37
        unsigned extra=joint37_evidence(s,row);
        int available=s->frame>=s->weak_ready;
#ifdef IFORD_GATE40
        /* Keep the original K1 onset. Only a standard K2 can take over. */
        if (extra==2 && s->frame/2<s->replace_until) available=1;
#endif
        if (extra && available) {
#ifdef IFORD_GATE40
            s->replace_until=s->provisional ? s->frame/2+7 : 0;
#endif
            s->weak_ready=s->frame+30;
            if (s->frame/2>=s->primary_until) {
                s->weak=1;
                s->word=extra;
                s->due=s->frame/2+6;
                s->peak=-1.f;
            }
        }
#endif
#ifdef IFORD_GATE55
        float value=0.f;
        unsigned w=pair55(s,row,&value);
        if (w) {
#else
        unsigned w = row[1]>row[2] ? 1 : 2;
        if (row[w]<=row[0]) w=0;
        float p = w ? 1.f/(1.f+expf(row[0]-row[w])+expf(row[3-w]-row[w])) : 0.f;
        if (w && w==s->previous) {
            float value = fminf(p,s->previous_p);
#endif
            if (s->frame>=s->ready && value>=.50f) {
#ifdef IFORD_JOINT37
                s->weak=0;
                s->primary_until=s->frame/2+15;
#endif
                s->ready = s->frame+30;
                s->due = s->frame/2+6;
                s->word = w;
                s->peak = value;
#ifdef IFORD_GATE38
                if (s->due<=s->verify_until[w-1]) s->peak=-1.f;
#endif
            } else if (s->peak>=0 && w==s->word && value>s->peak) s->peak=value;
        }
#ifndef IFORD_GATE55
        s->previous = w;
        s->previous_p = p;
#endif
    }
    if (!s->word || s->frame/2-1!=s->due) return 0;
    unsigned w=s->word;
#ifdef IFORD_GATE39
    if (s->weak) ++s->rescue_count;
    else if (s->peak<0) ++s->recheck_count;
    else ++s->primary_count;
#endif
    s->word=0;
    *peak=s->peak;
    return w;
}
