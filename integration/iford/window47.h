/* Research-only. Cache fbank frames by exact sample offset within one PCM
 * generation. The verifier still starts a fresh context for every request. */
#pragma once
#include "r1d_pcm.h"
#include "reference64_fbank.h"
#include "window_bank.h"

typedef struct {
    uint64_t tag[256], next;
    double mel[256][80];
    unsigned reused, computed, rows;
    float features[80][400];
    window_bank bank;
    r1d_fbank_tables tables;
    r1d_pcm pcm;
} window47;

static window47 w47;

static int frame47(void *opaque, const int16_t samples[400], double row[80]) {
    window47 *w=opaque;
    uint64_t offset=w->next;
    w->next+=160;
    unsigned i=(unsigned)(offset/160)%256;
    if (w->tag[i]==offset+1) {
        memcpy(row,w->mel[i],sizeof w->mel[i]);
        ++w->reused;
    } else {
        if (sparse_frame(&w->bank,samples,row)) return -1;
        memcpy(w->mel[i],row,sizeof w->mel[i]);
        w->tag[i]=offset+1;
        ++w->computed;
    }
    return 0;
}

static int context47(void *opaque,int event,uint64_t index,uint64_t center,
                     uint64_t end,int eof,const double *row) {
    window47 *w=opaque;
    if (event==R1DCF_EVENT_FBANK) return 0;
    if (event!=R1DCF_EVENT_CONTEXT || eof || index!=w->rows || index>=80 ||
        center!=index*3 || end!=720+480*index) return 1;
    for (unsigned i=0;i<400;i++) w->features[index][i]=(float)row[i];
    ++w->rows;
    return 0;
}

static int chunk47(const int16_t *pcm,size_t count,const double *table47,
                   int first,float *dst) {
    if (first) {
        w47.rows=0;
        w47.tables=(r1d_fbank_tables){R1DCF_TABLE_SCHEMA,400,80*257,table47,table47+400};
        if (r1d_fbank_fbank_init(&w47.bank.bank,&w47.tables)) return -1;
        find_spans(&w47.bank);
        if (r1d_pcm_init(&w47.pcm,frame47,&w47,context47,&w47)) return -1;
    }
    size_t used=0;
    if (r1d_pcm_feed(&w47.pcm,(const unsigned char *)pcm,count*2,&used) || used!=count*2)
        return -1;
    if (dst) memcpy(dst,w47.features,w47.rows*sizeof w47.features[0]);
    return (int)w47.rows;
}
