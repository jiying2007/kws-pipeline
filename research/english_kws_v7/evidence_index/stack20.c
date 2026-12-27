#include "stack20.h"
#include <math.h>
#include <string.h>
void kws_stack20_init(kws_stack20_state *s){if(s)memset(s,0,sizeof(*s));}
int kws_stack20_push(kws_stack20_state *s,const float mel[80],float out[160]){
 if(!s||!mel||!out||s->used>1)return -1;
 for(int i=0;i<80;i++)if(!isfinite(mel[i]))return -1;
 for(int i=0;i<40;i++)s->cur[s->used*40+i]=.5f*mel[2*i]+.5f*mel[2*i+1];
 if(++s->used<2)return 0;
 memcpy(out,s->prev,80*sizeof(float));memcpy(out+80,s->cur,80*sizeof(float));memcpy(s->prev,s->cur,80*sizeof(float));s->used=0;return 1;
}
