#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <stdio.h>
void *kws_rn_create(void);
void kws_rn_destroy(void *);
size_t kws_rn_state_bytes(void);
int kws_rn_process(void *,const double *,double *,int);
#define CHECK(x) do {if(!(x)){fprintf(stderr,"failure line %d\n",__LINE__);return 1;}}while(0)
int main(void){
 double x[160]={0},y[160]={0};void *s=kws_rn_create();CHECK(s);CHECK(kws_rn_state_bytes()>0);
 CHECK(kws_rn_process(NULL,x,y,1)==-1);CHECK(kws_rn_process(s,x,y,2)==-1);
 x[0]=NAN;CHECK(kws_rn_process(s,x,y,1)==-2);x[0]=0;
 CHECK(kws_rn_process(s,x,y,1)==0);CHECK(kws_rn_process(s,x,y,0)==-4);
 CHECK(kws_rn_process(s,x,y,1)==0);for(int i=0;i<160;i++)CHECK(isfinite(y[i]));
 kws_rn_destroy(s);puts("C11 guard PASS");return 0;
}
