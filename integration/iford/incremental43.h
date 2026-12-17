/* Research only. Incremental R1 features and projection histories, one worker. */
#pragma once
#include "r1d_pcm.h"
#include "reference64_fbank.h"
#include "window_bank.h"
#include "classifier43.h"
#ifdef IFORD_GATE48
#include "soft48.h"
#endif
#ifdef IFORD_GATE45
#include "temporal45.h"
#endif

typedef struct {
    r1d_pcm pcm;
    r1d_fbank_tables tables;
    window_bank bank;
    float x[14][400], state[4][11][128], history[4][128], path[2][3];
    unsigned rows, chunks;
    float sequence[2], word[2], joint[2];
#ifdef IFORD_GATE48
    float sum48[2][3], soft[2];
#endif
#ifdef IFORD_GATE47
    float cross[2];
#endif
#ifdef IFORD_GATE45
    temporal45 temporal[TEMPORAL_COUNT];
#endif
} stream43;

static int s43_context(void *opaque,int event,uint64_t index,uint64_t center,
                       uint64_t end,int eof,const double *row) {
    stream43 *s=opaque;
    if (event==R1DCF_EVENT_FBANK) return 0;
    if (event!=R1DCF_EVENT_CONTEXT || eof || s->rows>=14 ||
        center!=3*index || end!=720+480*index) return 1;
    for (unsigned j=0;j<400;j++)
        s->x[s->rows][j]=((float)row[j]-norm[j])*norm[400+j];
    ++s->rows;
    return 0;
}

static int s43_init(stream43 *s) {
    memset(s,0,sizeof *s);
    s->tables=(r1d_fbank_tables){R1DCF_TABLE_SCHEMA,400,80*257,table,table+400};
    if (r1d_fbank_fbank_init(&s->bank.bank,&s->tables)) return -1;
    find_spans(&s->bank);
    return r1d_pcm_init(&s->pcm,sparse_frame,&s->bank,s43_context,s);
}

static int s43_push(stream43 *s,const void *pcm43,size_t bytes) {
    size_t used=0;
    return r1d_pcm_feed(&s->pcm,pcm43,bytes,&used) || used!=bytes;
}

static void s43_score(stream43 *s,const float *logits,float prob[10][5]) {
#ifndef IFORD_GATE45
    static const unsigned ids[]={0,1027,1401,1462,2093};
#endif
    float best[2]={0};
    for (unsigned i=0;i<10;i++,logits+=2601) {
#ifdef IFORD_GATE45
        float *p=prob[i];
        posterior45(logits,p);
#else
        float peak=logits[0],sum=0;
        for (unsigned j=1;j<2601;j++) if (logits[j]>peak) peak=logits[j];
        for (unsigned j=0;j<2601;j++) sum+=expf(logits[j]-peak);
        float *p=prob[i];
        for (unsigned j=0;j<5;j++) p[j]=expf(logits[ids[j]]-peak)/sum;
#endif
        for (unsigned k=0;k<2;k++) {
            float *v=s->path[k];
            best[k]=fmaxf(best[k],v[2]*p[4]);
            v[2]=fmaxf(.92f*v[2],v[1]*p[3]);
            v[1]=fmaxf(.92f*v[1],v[0]*p[k?4:2]);
            v[0]=fmaxf(.92f*v[0],p[k?3:1]);
        }
    }
#ifdef IFORD_GATE48
    step48(s->sum48,prob,s->soft);
#endif
    memmove(s->history,s->history+1,3*sizeof s->history[0]);
    for (unsigned j=0;j<128;j++) {
        float sum=0;
        for (unsigned i=1;i<11;i++) sum+=s->state[3][i][j];
        s->history[3][j]=sum*.1f;
    }
    float x[512];
#ifdef IFORD_GATE45
    step45(s->temporal,s->history[3],prob);
#endif
    memcpy(x,s->history,sizeof x);
#ifdef IFORD_GATE47
    float previous[2]={s->word[0],s->word[1]};
#endif
    h41_mlp(x,512,cls43_0,cls43_1,cls43_2,cls43_3,cls43_4,cls43_5,s->word);
    for (unsigned k=0;k<2;k++) {
#ifdef IFORD_GATE47
        s->cross[k]=sqrtf(fmaxf(s->sequence[k]*s->word[k],sqrtf(sqrtf(best[k]))*previous[k]));
#endif
        s->sequence[k]=sqrtf(sqrtf(best[k]));
        s->joint[k]=sqrtf(s->sequence[k]*s->word[k]);
    }
}
