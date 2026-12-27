#include "embedding_ring.h"
#include <math.h>
#include <string.h>
int kws_embedding_init(kws_embedding_ring *r,const float *bias,const float *query){
    if(!r||!bias||!query)return -1;
    for(unsigned k=0;k<KWS_EMBED_DIM;k++)if(!isfinite(bias[k]))return -1;
    for(unsigned i=0;i<KWS_EMBED_ROLES*KWS_EMBED_DIM;i++)if(!isfinite(query[i]))return -1;
    memset(r,0,sizeof(*r));memcpy(r->bias,bias,sizeof(r->bias));
    for(unsigned j=0;j<KWS_EMBED_ROLES;j++){
        double s=0.;for(unsigned k=0;k<KWS_EMBED_DIM;k++){double x=query[j*KWS_EMBED_DIM+k];s+=x*x;}
        s=fmax(sqrt(s),1e-8);
        for(unsigned k=0;k<KWS_EMBED_DIM;k++)r->q[j][k]=query[j*KWS_EMBED_DIM+k]/s;
    }
    return 0;
}
int kws_embedding_tick(kws_embedding_ring *r,const float *projected,float *dist){
    if(!r||!projected||!dist||r->count>KWS_EMBED_AGES||r->head>=KWS_EMBED_AGES)return -1;
    for(unsigned k=0;k<KWS_EMBED_DIM;k++)if(!isfinite(projected[k]))return -1;
    for(unsigned i=0;i<KWS_EMBED_AGES*KWS_EMBED_ROLES;i++)dist[i]=INFINITY;
    memcpy(r->x[r->head],projected,sizeof(r->x[0]));r->head=(r->head+1)%KWS_EMBED_AGES;
    if(r->count<KWS_EMBED_AGES)r->count++;
    double s[KWS_EMBED_DIM]={0};
    for(unsigned a=0;a<r->count;a++){
        unsigned j=(r->head+KWS_EMBED_AGES-1-a)%KWS_EMBED_AGES;
        for(unsigned k=0;k<KWS_EMBED_DIM;k++)s[k]+=r->x[j][k];
        if(a<4)continue;
        double d=0.,v[KWS_EMBED_DIM];for(unsigned k=0;k<KWS_EMBED_DIM;k++){v[k]=s[k]/(a+1)+r->bias[k];d+=v[k]*v[k];}
        d=fmax(sqrt(d),1e-8);
        for(unsigned role=0;role<KWS_EMBED_ROLES;role++){double dot=0.;for(unsigned k=0;k<KWS_EMBED_DIM;k++)dot+=r->q[role][k]*v[k]/d;dist[a*KWS_EMBED_ROLES+role]=(float)(1.-fmin(1.,fmax(-1.,dot)));}
    }
    return 0;
}
