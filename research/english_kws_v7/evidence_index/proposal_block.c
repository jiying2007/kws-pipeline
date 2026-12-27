#include "proposal_block.h"
#include <math.h>
#include <limits.h>
#include <string.h>
int kws_block_init(kws_block_state *s,unsigned block){
    if(!s||!block||block>INT_MAX)return -1;
    memset(s,0,sizeof(*s));s->block=block;s->best=INFINITY;return 0;
}
static int emit(kws_block_state *s,kws_block_event *o){
    int ok=s->active;
    if(ok){o->start=s->best_start;o->end=s->best_end;o->role=s->best_role;o->confirm=s->tick-1;o->distance=s->best;}
    s->active=0;s->used=0;s->best=INFINITY;return ok;
}
int kws_block_push(kws_block_state *s,const double *d,size_t ages,kws_block_event *o){
    if(!s||!d||!o||!ages||ages>INT_MAX||s->finished||!s->block||s->tick==INT_MAX)return -1;
    for(size_t a=0;a<ages;a++)for(int r=0;r<2;r++){
        double x=d[2*a+r];if(isnan(x)||x==-INFINITY||(isfinite(x)&&a>(size_t)s->tick))return -1;
    }
    for(size_t a=0;a<ages;a++)for(int r=0;r<2;r++){
        double x=d[2*a+r];if(isfinite(x)&&x<s->best){s->best=x;s->best_start=s->tick-(int32_t)a;s->best_end=s->tick;s->best_role=r;s->active=1;}
    }
    s->tick++;s->used++;return s->used==s->block?emit(s,o):0;
}
int kws_block_finish(kws_block_state *s,kws_block_event *o){
    if(!s||!o||s->finished||!s->block)return -1;
    s->finished=1;return s->used?emit(s,o):0;
}
