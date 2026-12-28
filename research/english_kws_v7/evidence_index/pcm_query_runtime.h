#ifndef KWS_PCM_QUERY_RUNTIME_H
#define KWS_PCM_QUERY_RUNTIME_H
#include "pcm40_c11.h"
#include "causal_conv_gru.h"
#include "multistart_query.h"
#define KWS_QR_DIM 43
/* Complete ordinary-query research runtime. Caller owns immutable weights,
 * normalization, query embedding, tables and ring storage. Scores are raw
 * normalized alignment energies; event logic and calibration are external.
 * A shared encoder for competing queries is a separate architecture. */
typedef int (*kws_qr_emit)(void *ctx,const float *scores,size_t window,const float *local,size_t states,uint64_t end_sample);
typedef struct {
    kws_pcm40_state pcm;
    kws_cg_state encoder;
    kws_mq_ring ring;
    const kws_pcm40_tables *tables;
    kws_cg_weights weights;
    const float *mu,*sd,*A,*b,*embedding;
    float *local,*scores;
    kws_qr_emit emit;
    void *ctx;
} kws_qr_runtime;
int kws_qr_reset(kws_qr_runtime *r);
int kws_qr_push(kws_qr_runtime *r,const int16_t *pcm,size_t count);
#endif
