#ifndef KWS_ANY_COMPLETION_H
#define KWS_ANY_COMPLETION_H
#include <stddef.h>
#include <stdint.h>
/* Exact event: at least one contiguous sequence of M collapsed emissions
 * with <= G intervening no-emission frames, ending in last owned frames.
 * Arbitrary native labels/blank. NOT a count over the whole fixed window.
 * The corresponding bounded lexical query event is a subset.
 * Caller-owned, double-aligned, nonaliasing scratch. */
size_t kws_any_scratch_bytes(size_t classes,size_t M,size_t G);
int kws_any_completion(const float *p,size_t T,size_t C,uint16_t blank,size_t M,
                       size_t last,size_t G,void *scratch,size_t bytes,double *out);
#endif
