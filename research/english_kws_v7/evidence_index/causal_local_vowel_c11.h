#ifndef KWS_CAUSAL_LOCAL_VOWEL_H
#define KWS_CAUSAL_LOCAL_VOWEL_H
#include "pcm40_c11.h"
#include <stddef.h>
#include <stdint.h>
/* Research-only 65ms local spectral vowel detector. 0/1 are local broad role candidates, 2 is OTHER. */
typedef struct {
    float w[101][3], mean[100], scale[100];
    size_t dim; int adapt;
} kws_local_vowel_model;
typedef struct {
    int16_t pcm[400];
    float frames[5][20],mean[20];
    size_t used,frames_seen,slot;
    uint64_t samples;
    int valid,quiet,gate[5],run[2],off[2],armed[2],failed;
} kws_local_vowel_state;
typedef int(*kws_local_vowel_emit)(void*,uint64_t,const float*,int,int,int);
void kws_local_vowel_reset(kws_local_vowel_state *s);
/* Callback at each completed 5-frame window: scores, gate, role -1/0/1, event -1/0/1.
 * Callback failure consumes through that frame and returns -1. State is terminal
 * until explicit reset; samples is total consumed, not count of the input chunk.
 * Invalid arguments consume zero samples. */
int kws_local_vowel_push(kws_local_vowel_state *s,const kws_pcm40_tables *tables,const kws_local_vowel_model *model,const int16_t *pcm,size_t count,kws_local_vowel_emit emit,void *ctx);
#endif
