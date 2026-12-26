#ifndef KWS_CONDITIONAL_STATE_LOCATOR_C11_H
#define KWS_CONDITIONAL_STATE_LOCATOR_C11_H
#include <stddef.h>
/* Caller-owned storage. No model or teacher inference. Returned masses are
 * conditional alignment scores, never calibrated keyword probabilities. */
int kws_csl_prepare(const float *w,const float *mu,const float *sd,size_t f,size_t c,const unsigned *phones,size_t q,double *projected,size_t n);
int kws_csl_energies(const double *lp,const double *x,size_t t,size_t f,size_t c,const unsigned *phones,size_t q,const double *projected,double *scores,size_t n);
int kws_csl_state(const double *scores,size_t t,const unsigned *phones,size_t q,size_t position,double *workspace,size_t n,double *occ,double *mass);
#endif
