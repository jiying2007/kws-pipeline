#ifndef KWS_PHONE_LOOP_H
#define KWS_PHONE_LOOP_H
#include <stddef.h>
#include <stdint.h>
/* Same-span scaled forward likelihoods. Explicit SIL id 0; positive query phones 1..39. */
int kws_loop_span(const float *probs,size_t frames,const double *prior,const double *stay,const uint16_t *query,size_t qlen,double *num,double *den);
/* Full physical 4-frame release clock. six widths fixed by caller; output [floor(frames/4), nquery]. */
int kws_loop_scan(const float *probs,size_t frames,const double *prior,const double *stay,const uint16_t *queries,size_t stride,const uint16_t *lens,size_t nq,const uint16_t *widths,size_t nw,float *ratio,float *absolute,uint16_t *best_width);
/* Mode 1 conditions the keyword graph on its given phone sequence: deterministic advance,
   start probability SIL prior vs remaining mass for first phone. Ratio need not be <=1. */
int kws_loop_span_mode(const float *probs,size_t frames,const double *prior,const double *stay,const uint16_t *query,size_t qlen,double *num,double *den,int conditional);
int kws_loop_scan_mode(const float *probs,size_t frames,const double *prior,const double *stay,const uint16_t *queries,size_t stride,const uint16_t *lens,size_t nq,const uint16_t *widths,size_t nw,float *ratio,float *absolute,uint16_t *best_width,int conditional);
#endif
