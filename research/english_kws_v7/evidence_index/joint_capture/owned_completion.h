#ifndef KWS_OWNED_COMPLETION_H
#define KWS_OWNED_COMPLETION_H
#include <stddef.h>
#include <stdint.h>
/* State allocation requires ordinary malloc-compatible alignment.
   Native blank may be any index, including nonzero; token 0 is valid if not blank.
   The caller must submit each physical posterior frame once, in monotone order.
   The API does not impose a maximum token gap or callback cooldown. */
size_t kws_owned_bytes(void);
int kws_owned_init(void *state,size_t raw,size_t blank,const uint16_t *query,size_t query_len);
/* Probability of at least one new collapsed-string completion inside this submitted interval.
   Unconditional decoder state persists across intervals; the no-hit survivor is per interval.
   A repeated raw nonblank label is not a new collapsed token. */
int kws_owned_update(void *state,const float *probabilities,size_t frames,double *mass);
#endif
