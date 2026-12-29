#include "multistart_query.h"
#include <math.h>
#include <stdint.h>
static float logadd(float a,float b)
{
    if(a==-INFINITY)return b;
    if(b==-INFINITY)return a;
    float x=a>b?a:b,y=a>b?b:a;
    return x+log1pf(expf(y-x));
}
int kws_mq_ring_init(kws_mq_ring *r,float *rows,size_t rc,float *counts,size_t cc,size_t n,size_t w)
{
    if(!r||!rows||!counts||!n||w<n||w>SIZE_MAX/n||rc<w*n||cc<w)return -1;
    r->rows=rows;r->counts=counts;r->states=n;r->window=w;r->cursor=0;r->live=0;
    float c=0;
    for(size_t a=0;a<w;a++){
        if(a>=n)c+=logf((float)a/(float)(a+1-n));
        counts[a]=c;
    }
    return 0;
}
int kws_mq_ring_push(kws_mq_ring *r,const float *local,size_t n,float *scores,size_t cap)
{
    if(!r||!r->rows||!r->counts||!local||!scores||!r->states||n!=r->states||cap<r->window)return -1;
    size_t w=r->window,cur=r->cursor;
    for(size_t j=0;j<n;j++)if(!isfinite(local[j]))return -1;
    size_t live=r->live<w?r->live+1:w;
    for(size_t a=0;a<w;a++)scores[a]=-INFINITY;
    for(size_t a=0;a<live;a++){
        size_t slot=cur>=a?cur-a:w-(a-cur);
        float *row=r->rows+slot*n;
        if(!a){row[0]=local[0];for(size_t j=1;j<n;j++)row[j]=-INFINITY;}
        else {
            for(size_t j=n-1;j>0;j--)row[j]=local[j]+logadd(row[j],row[j-1]);
            row[0]+=local[0];
        }
        if(a+1>=n)scores[a]=(row[n-1]-r->counts[a])/(float)(a+1);
    }
    r->live=live;r->cursor=cur+1==w?0:cur+1;
    return 0;
}
