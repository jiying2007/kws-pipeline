#ifndef KWS_EMBEDDING_RING_H
#define KWS_EMBEDDING_RING_H
#include <stddef.h>
#define KWS_EMBED_DIM 32
#define KWS_EMBED_AGES 35
#define KWS_EMBED_ROLES 2
typedef struct {
    float x[KWS_EMBED_AGES][KWS_EMBED_DIM];
    double q[KWS_EMBED_ROLES][KWS_EMBED_DIM];
    float bias[KWS_EMBED_DIM];
    unsigned head, count;
} kws_embedding_ring;
int kws_embedding_init(kws_embedding_ring *r,const float *bias,const float *query);
int kws_embedding_tick(kws_embedding_ring *r,const float *projected,float *dist);
#endif
