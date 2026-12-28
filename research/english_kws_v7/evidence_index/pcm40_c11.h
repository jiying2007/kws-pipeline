#ifndef KWS_PCM40_C11_H
#define KWS_PCM40_C11_H
#include <stddef.h>
#include <stdint.h>
/* 16-kHz mono PCM16, 400-point snip-edge window, hop 160,
 * 512 FFT, 80 mel bins, pair means, four-frame causal stack.
 * No terminal flush or padding. Caller owns state and shared immutable tables. */
typedef struct {
    double win[400], re[256],im[256],weight[257][2];
    int16_t index[257][2];
} kws_pcm40_tables;
typedef struct {
    int16_t pcm[400];
    float stack[160];
    size_t used,frames;
    uint64_t samples;
} kws_pcm40_state;
typedef int (*kws_pcm40_emit)(void *context,const float *features,uint64_t end_sample);
void kws_pcm40_init_tables(kws_pcm40_tables *t);
void kws_pcm40_reset(kws_pcm40_state *s);
/* One exact 400-sample frame, shared log-Mel pair means. Caller supplies full frame. */
int kws_pcm40_frame(const kws_pcm40_tables *t,const int16_t *pcm,float *out40);
/* Returns -1 on invalid input/callback failure; state consumed through that tick.
 * Caller must stop or explicitly reset after callback failure. */
int kws_pcm40_push(kws_pcm40_state *s,const kws_pcm40_tables *t,const int16_t *pcm,size_t count,kws_pcm40_emit emit,void *ctx);
#endif
