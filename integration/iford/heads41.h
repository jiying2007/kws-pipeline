/* Research only. Separate histories for the temporal proposal head and the
 * FSMN scan. No extra channel, capture stream or retained raw audio. */
#pragma once
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include "heads41_weights.h"
#ifdef IFORD_SCAN56_CALIBRATED
#include "scan56_weights.h"
/* Only the periodic K2 hard-match branch calls this after applying its floor. */
static inline int scan56_supported(const float hard[2], const float soft[2]) {
    float score=support56[4]+support56[0]*hard[0]+support56[1]*hard[1]
                +support56[2]*soft[0]+support56[3]*soft[1];
    return isfinite(score) && score>=0.f;
}
#endif
#ifdef IFORD_GATE45
#include "normalizer45.h"
#endif

typedef struct {
    float history[40][5];
    unsigned proposed, pending, word, source, last_extra[2];
    unsigned scans, learned, duplicates;
#ifdef IFORD_GATE42
    unsigned recent_scans, recent_correctable;
    float soft_max[2], hard_max[2];
#endif
    uint64_t due, available, loud_until, last[2];
#ifdef IFORD_GATE44B
    uint64_t repeat_at[2];
    float repeat_pair[2], repeat_score[2];
#endif
} heads41;

#ifdef IFORD_GATE44B
/* Two independent observations, both conditioned on recent first-stage evidence. */
static inline void repeat_observe(heads41 *h, unsigned source, uint64_t block,
                                  const float pair[32][2], const float score[2]) {
    if (!(score[1]>score[0] && score[1]<=1.f)) return;
    float peak[2]={0};
    for (unsigned j=0;j<32;j++)
        for (unsigned k=0;k<2;k++) peak[k]=fmaxf(peak[k],pair[j][k]);
    if (!(peak[1]>peak[0])) return;
    h->repeat_at[source]=block;
    h->repeat_pair[source]=peak[1];
    h->repeat_score[source]=score[1];
}

static inline int repeat_agrees(const heads41 *h, uint64_t block, const float limit[4]) {
    if (!block || !h->repeat_at[0] || !h->repeat_at[1] ||
        (h->repeat_at[0]!=block && h->repeat_at[1]!=block) ||
        block-h->repeat_at[0]>15 || block-h->repeat_at[1]>15) return 0;
    return limit[1]<=.70f && limit[3]<=.50f &&
           h->repeat_pair[0]>=.45f && h->repeat_pair[1]>=.45f &&
           h->repeat_score[0]>=.30f && h->repeat_score[1]>=.50f;
}
#endif

enum { H41_BASE, H41_LEARNED, H41_SCAN, H41_SOFT, H42_SCAN_SOFT, H42_CORRECTED };
#ifdef IFORD_GATE47
static inline float repeat47(unsigned source,const float hard[2],const float learned[2],
                             const float limit[4]) {
    return source==H41_SCAN && hard[1]>hard[0] && hard[1]>=.50f && hard[1]<=1.f &&
           learned[1]>=.60f && learned[1]<.90f && limit[1]<=.70f && limit[3]<=.50f
           ? hard[1] : 0.f;
}
#endif

#ifdef IFORD_GATE42
/* Only reassign a proposal when the requested word has no hard match.
 * A scan without a hard match may instead use the sequence head. */
static inline unsigned h42_select(unsigned mask, unsigned *source, const float hard[2],
                                  const float learned[2], const float limits[4], float *score) {
    unsigned k;
    if (*source==H41_SCAN && !hard[0] && !hard[1]) {
        k=learned[1]>learned[0];
        if (!(learned[k]>=fmaxf(.75f,limits[k+2]) && learned[k]<=1.f)) return 0;
        *source=H42_SCAN_SOFT;
        *score=learned[k];
    } else if ((mask==1 || mask==2) && !hard[mask-1]) {
        k=2-mask;
        if (!(hard[k]>=fmaxf(.60f,limits[k+2]) && hard[k]<=1.f)) return 0;
        *source=H42_CORRECTED;
        *score=hard[k];
    } else return 0;
    return k+1;
}
#endif

static inline int h41_accept(heads41 *s, uint64_t block, unsigned word) {
    unsigned k=word-1;
    if (s->last[k] && block-s->last[k]<30 && (s->source || s->last_extra[k])) return 0;
    s->last[k]=block;
    s->last_extra[k]=s->source;
    return 1;
}

/* A scan owns the same staged buffer as the word head. Original requests
 * preempt either new path. A learned request preempts a periodic scan. */
static inline unsigned h41_schedule(heads41 *s, uint64_t block, unsigned mean,
                                    int busy, size_t *staged) {
    unsigned w=s->proposed;
    s->proposed=0;
    s->source=H41_BASE;
    if (mean>=512) s->loud_until=block+12;
    if (busy) {
        if (s->pending) *staged=0;
        s->pending=0;
        s->available=block+9;
        return 0;
    }
    if (w && block>=s->available && s->pending!=H41_LEARNED) {
        *staged=0;
        s->due=block+6;
        s->pending=H41_LEARNED;
        s->word=w;
        s->available=block+15;
    } else if (!s->pending && block%15==8 && block<s->loud_until) {
        *staged=0;
        s->pending=H41_SCAN;
        s->due=block+6;
    }
    if (s->pending && block==s->due) {
        s->source=s->pending;
        s->pending=0;
        return s->source==H41_SCAN ? 3 : s->word;
    }
    s->source=H41_BASE;
    return 0;
}

static inline void h41_mlp(float *x, unsigned n, const float *mean, const float *std,
                           const float *w, const float *b, const float *u, const float *c,
                           float out[2]) {
    for (unsigned j=0;j<n;j++) x[j]=fminf(6.f,fmaxf(-6.f,(x[j]-mean[j])/std[j]));
    out[0]=c[0]; out[1]=c[1];
    for (unsigned i=0;i<16;i++) {
        float z=b[i];
        for (unsigned j=0;j<n;j++) z+=x[j]*w[n*i+j];
        if (z>0) {
            out[0]+=z*u[i];
            out[1]+=z*u[16+i];
        }
    }
    for (unsigned i=0;i<2;i++) out[i]=1.f/(1.f+expf(-out[i]));
}

#define H41_RUN(name,x,n,out) h41_mlp(x,n,h41_##name##0,h41_##name##1,h41_##name##2, \
                                       h41_##name##3,h41_##name##4,h41_##name##5,out)

static inline void h41_primary(heads41 *s, uint64_t frame, const float *phones,
                               float f[2][3], float threshold) {
    float x[32]={0}, y[2];
    unsigned at=(unsigned)((frame-1)%40);
    for (unsigned j=0;j<5;j++) s->history[at][j]=phones[j];
    if (s->proposed) return;
    for (unsigned k=0;k<2;k++) {
        float *a=x+6*k;
        a[0]=f[k][0]; a[1]=f[k][1]; a[2]=f[k][2]; a[3]=sqrtf(a[0]*a[2]);
        a[4]=f[1-k][0]; a[5]=f[1-k][2];
    }
    for (unsigned i=0;i<40;i++) {
        const float *p=s->history[(at+1+i)%40];
        for (unsigned j=0;j<5;j++) {
            unsigned dst=12+4*j+i/10;
            if (p[j]>x[dst]) x[dst]=p[j];
        }
    }
    H41_RUN(primary,x,32,y);
    unsigned k=y[1]>y[0];
    if (y[k]>=threshold) s->proposed=k+1;
}

/* Sum all CTC alignments entering the final syllable, retaining full
 * competition from all 2601 logits. Only the last 600 ms can finish a word. */
static inline int h41_secondary(const float *rows, unsigned n, float out[2]) {
#ifndef IFORD_GATE45
    static const unsigned id[5]={0,1027,1401,1462,2093};
#endif
    static const unsigned path[2][7]={{1,0,2,0,3,0,4},{3,0,4,0,3,0,4}};
    float state[2][7]={{0}}, x[4]={0};
    if (!n || n>80) return -1;
    for (unsigned i=0;i<n;i++,rows+=2601) {
#ifdef IFORD_GATE45
        float p[5];
        if (!valid(rows,2601)) return -1;
        posterior45(rows,p);
#else
        float top=rows[0], sum=0, p[5];
        for (unsigned j=1;j<2601;j++) if (rows[j]>top) top=rows[j];
        for (unsigned j=0;j<2601;j++) {
            if (!isfinite(rows[j])) return -1;
            if (rows[j]-top>=-20.f) sum+=expf(rows[j]-top);
        }
        for (unsigned j=0;j<5;j++) p[j]=expf(rows[id[j]]-top)/sum;
#endif
        for (unsigned k=0;k<2;k++) {
            float *a=state[k];
            for (int j=6;j>=0;j--) {
                float z=j ? a[j-1] : 1.f;
                if (j<6) z+=a[j];
                if (j>=2 && !(j&1)) z+=a[j-2];
                a[j]=z*p[path[k][j]];
            }
            if (i+20>=n) {
                if (a[6]>x[k]) x[k]=a[6];
                x[2+k]+=a[6];
            }
        }
    }
    for (unsigned i=0;i<4;i++) x[i]=logf(fmaxf(x[i],1e-12f));
    H41_RUN(secondary,x,4,out);
    return 0;
}
#undef H41_RUN
