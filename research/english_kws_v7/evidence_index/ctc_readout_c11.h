#ifndef KWS_CTC_READOUT_C11_H
#define KWS_CTC_READOUT_C11_H
#include <stddef.h>
/* Row-major dense readout of causal hidden vector, stable log-softmax.
 * Caller owns output; no model allocation or decoding. */
int kws_ctc_logpost(const float *hidden,size_t dim,const float *weights,const float *bias,size_t classes,float *out,size_t cap);
#endif
