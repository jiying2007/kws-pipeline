#ifndef KWS_CTC_CONSUME_H
#define KWS_CTC_CONSUME_H
#include <stddef.h>
#include <stdint.h>
/* max_gap: number of intervening frames (not distance between emissions).
   mode 0: consecutive blanks; mode 1: any frame without new CTC emission.
   q uses native labels, arbitrary native blank. last owns final frames.
   prior_raw: optional distribution at immediately preceding consumed frame; NULL means blank initial raw.
   Max query 32, native classes 512, bound 128. */
int kws_consume_mass(const float *p,size_t T,size_t C,uint16_t blank,
    const uint16_t *q,size_t M,size_t last,size_t max_gap,int mode,const float *prior_raw,void *scratch,size_t scratch_bytes,double *out);
/* Caller-owned, double-aligned, nonaliasing scratch; no allocation. */
size_t kws_consume_scratch_bytes(size_t query_length,size_t max_gap);
#endif
