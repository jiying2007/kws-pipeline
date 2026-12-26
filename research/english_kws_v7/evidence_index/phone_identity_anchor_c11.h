#ifndef KWS_PHONE_IDENTITY_ANCHOR_C11_H
#define KWS_PHONE_IDENTITY_ANCHOR_C11_H
#include <stddef.h>
/* Per-state exact phone-vs-blank logit odds, bounded scale; zero indicates boundary. */
int kws_phone_anchor_tick(const float *logits,size_t classes,const unsigned *states,size_t n,float scale,float *out);
#endif
