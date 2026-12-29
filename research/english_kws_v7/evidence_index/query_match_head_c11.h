#ifndef KWS_QUERY_MATCH_HEAD_C11_H
#define KWS_QUERY_MATCH_HEAD_C11_H
#include <stddef.h>
/* All matrices row-major float. Query tokens in 1..vocabulary-1. Learned
 * context tables have vocabulary+3 rows; boundary IDs vocabulary,
 * vocabulary+1; context sentinel vocabulary+2. All storage caller-owned. */
int kws_qm_prepare(const float *E,const float *P,const float *N,size_t vocabulary,size_t dim,
                   const unsigned *tokens,size_t n,float *embedding,size_t cap);
int kws_qm_acoustic(const float *A,const float *b,size_t in_dim,size_t dim,
                    const float *input,float *projected,size_t cap);
int kws_qm_local(const float *projected,const float *embedding,size_t dim,size_t states,
                 float *scores,size_t cap);
#endif
