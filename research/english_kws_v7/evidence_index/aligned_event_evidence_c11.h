#ifndef KWS_ALIGNED_EVENT_EVIDENCE_C11_H
#define KWS_ALIGNED_EVENT_EVIDENCE_C11_H
#include <stddef.h>
#include <stdint.h>
/* Exact selected-state posterior for each phone is supplied Q-major.
 * 30 outputs: mean, min, final, lower quartile and std of six state values.
 * Caller owns scratch >= 6*Q+F+2*C doubles. Missing classes are neutral. */
int kws_aev_reduce(const double *lp,const double *x,size_t t,size_t f,size_t c,const unsigned *phones,size_t q,
 const double *occ,const double *mu,const double *sd,const double *w,const double *b,const uint8_t *present,
 double *out,double *scratch,size_t cap);
/* Fixed feature vector, caller-owned normalization and 16-hidden MLP. */
int kws_aev_logit(const double *features,size_t dim,const unsigned *cols,size_t n,const double *mu,const double *sd,
 const double *hw,const double *hb,size_t hidden,const double *ow,double ob,double *out);
#endif
