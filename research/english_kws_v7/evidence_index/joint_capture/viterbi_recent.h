#ifndef KWS_VITERBI_RECENT_H
#define KWS_VITERBI_RECENT_H
#include <stddef.h>
#include <stdint.h>
/* Highest-scoring strictly ordered CTC segment with last-token ENTRY in the last R frames.
 * Arbitrary outside prefix/suffix unscored. This is an alignment diagnostic, NOT completion probability.
 * first,last are inclusive frame indices per query token; unreachable returns 1, invalid -1. */
int kws_viterbi_recent(const float *lp,size_t T,size_t C,const uint16_t *q,size_t M,size_t R,double *score,int16_t *first,int16_t *last);
#endif
