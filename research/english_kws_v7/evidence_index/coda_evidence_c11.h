#ifndef KWS_CODA_EVIDENCE_C11_H
#define KWS_CODA_EVIDENCE_C11_H
#include <stddef.h>
#include <stdint.h>
#define KWS_CODA_BINS 80
#define KWS_CODA_FEATURES 320
typedef struct { double history[7][80], accum[80]; unsigned clock, count, pending; } kws_coda_feature;
int kws_coda_init(kws_coda_feature *s, unsigned clock);
int kws_coda_push(kws_coda_feature *s,const float *mel,double *out);
int kws_coda_logit(const double *x,const float *mu,const float *sd,const float *w,float b,double *out);
int kws_coda_gate(const uint64_t *samples,const double *logits,size_t n,uint64_t event,uint64_t lookback,uint64_t delay,int present,double *score,uint64_t *emission);
#endif
