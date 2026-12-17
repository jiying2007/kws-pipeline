/* Two causal, discriminative word heads. Each updates only its newest projection. */
#pragma once
#include <math.h>
#include <string.h>
#include "weights45.h"

typedef struct {
    float z[6][24];
    float word[2];
    unsigned ready;
} temporal45;

typedef struct {
    const float *mean,*std,*proj,*bias,*context,*offset,*weights,*prior;
} params45;

#define WEIGHTS45(i) {t45_##i##_0,t45_##i##_1,t45_##i##_2,t45_##i##_3, \
                      t45_##i##_4,t45_##i##_5,t45_##i##_6,t45_##i##_7}
#ifdef IFORD_GATE46
#include "weights46.h"
#ifdef IFORD_GATE49
#include "weights49.h"
enum { TEMPORAL_COUNT=4 };
static const params45 models45[]={WEIGHTS45(0),WEIGHTS45(1),WEIGHTS45(2),WEIGHTS45(3)};
#else
enum { TEMPORAL_COUNT=3 };
static const params45 models45[]={WEIGHTS45(0),WEIGHTS45(1),WEIGHTS45(2)};
#endif
#else
enum { TEMPORAL_COUNT=2 };
static const params45 models45[]={WEIGHTS45(0),WEIGHTS45(1)};
#endif
#undef WEIGHTS45

static inline void project45(float *z,const params45 *p,const float *input) {
    float x[136];
    for (unsigned i=0;i<136;i++)
        x[i]=fminf(6.f,fmaxf(-6.f,(input[i]-p->mean[i])/p->std[i]));
    for (unsigned i=0;i<24;i++) {
        float v=p->bias[i];
        for (unsigned j=0;j<136;j++) v+=x[j]*p->proj[i*136+j];
        z[i]=fmaxf(0.f,v);
    }
}

static inline void update45(temporal45 *s,const params45 *p,const float *input) {
    if (!s->ready) {
        /* History is padded before normalization, so padding is not a zero projection. */
        const float zero[136]={0};
        project45(s->z[0],p,zero);
        for (unsigned k=1;k<5;k++) memcpy(s->z[k],s->z[0],sizeof s->z[0]);
        s->ready=1;
    } else memmove(s->z,s->z+1,5*sizeof s->z[0]);
    project45(s->z[5],p,input);
    float y[3];
    memcpy(y,p->prior,sizeof y);
    for (unsigned i=0;i<32;i++) {
        float v=p->offset[i];
        for (unsigned k=0;k<6;k++)
            for (unsigned j=0;j<24;j++) v+=s->z[k][j]*p->context[i*144+k*24+j];
        if (v>0) for (unsigned j=0;j<3;j++) y[j]+=v*p->weights[j*32+i];
    }
    float top=fmaxf(y[0],fmaxf(y[1],y[2]));
    for (unsigned j=0;j<3;j++) y[j]=expf(y[j]-top);
    float sum=y[0]+y[1]+y[2];
    s->word[0]=y[1]/sum;
    s->word[1]=y[2]/sum;
}

static inline void step45(temporal45 state[TEMPORAL_COUNT],const float *embedding,const float q[10][5]) {
    float x[136]={0};
    memcpy(x,embedding,128*sizeof(float));
    for (unsigned t=0;t<10;t++) for (unsigned k=0;k<4;k++) {
        unsigned j=128+4*(t/5)+k;
        x[j]=fmaxf(x[j],q[t][1+k]);
    }
    for (unsigned j=128;j<136;j++) x[j]=sqrtf(x[j]);
    for (unsigned i=0;i<TEMPORAL_COUNT;i++) update45(state+i,models45+i,x);
}

enum { PATH45=1, WORD45, PAIR45, WORD46 };
static inline unsigned rescue45(const temporal45 state[TEMPORAL_COUNT], const float seq[2],
                                const float pairs[32][2], const float limit[4],
                                unsigned *source,float *score) {
    float rank[2]={0};
    for (unsigned i=0;i<32;i++)
        for (unsigned k=0;k<2;k++) rank[k]=fmaxf(rank[k],pairs[i][k]);
    for (unsigned k=0;k<2;k++) rank[k]=sqrtf(rank[k]*state[0].word[k]);
    const float *rows[]={seq,state[1].word,rank
#ifdef IFORD_GATE46
        ,state[2].word
#endif
    };
    const float levels[]={.70f,.999f,.70f,.999f};
    *source=0;
    for (unsigned i=0;i<sizeof rows/sizeof rows[0];i++) {
        unsigned k=rows[i][1]>rows[i][0];
        float v=rows[i][k];
        if (!(v>=levels[i] && v<=1.f)) continue;
        if (limit[k]>(k?.70f:.50f) || limit[k+2]>(k?.50f:.60f)) return 0;
        *score=v;
        *source=i+1;
        return k+1;
    }
    return 0;
}
