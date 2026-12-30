#ifndef KWS_WEIGHTED_CTC_H
#define KWS_WEIGHTED_CTC_H
#include <stddef.h>
#include <stdint.h>
/* 40 CTC symbols, blank 0. Weights for collapsed newly emitted phone only.
   Full-span exact raw log N, weighted log N, independent weighted log Z. */
int kws_ctc_lm_span(const float *probs,size_t frames,const double *weights,const uint16_t *query,size_t qlen,double *raw,double *weighted,double *den);
/* Four fixed-query-length scores: raw / exact weighted posterior / unweighted contrast /
   weighted posterior + independent window speech log factor. All share same physical span. */
int kws_ctc_lm_scan(const float *probs,size_t frames,const double *weights,const uint16_t *queries,size_t stride,const uint16_t *lens,size_t nq,const uint16_t *widths,size_t nw,const float *log_speech,float *scores,uint16_t *best);
#endif
