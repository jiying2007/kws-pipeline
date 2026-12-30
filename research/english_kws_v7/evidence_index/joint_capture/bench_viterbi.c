#define _POSIX_C_SOURCE 200809L
#include "viterbi_recent.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
int main(int argc,char **argv){
 if(argc!=2)return 1;
 FILE *f=fopen(argv[1],"rb");if(!f)return 2;uint32_t T,C,M;if(fread(&T,4,1,f)!=1||fread(&C,4,1,f)!=1||fread(&M,4,1,f)!=1||T>160||C>256||M>32)return 3;
 float *p=malloc((size_t)T*C*4);uint16_t q[32];if(!p||fread(p,4,(size_t)T*C,f)!=(size_t)T*C||fread(q,2,M,f)!=M)return 4;fclose(f);
 struct timespec a,b;double score=0,acc=0;int16_t first[32],last[32];if(kws_viterbi_recent(p,T,C,q,M,4,&score,first,last))return 5;
 const int n=20000;clock_gettime(CLOCK_MONOTONIC,&a);
 for(int i=0;i<n;i++){if(kws_viterbi_recent(p,T,C,q,M,4,&score,first,last))return 6;acc+=score;}
 clock_gettime(CLOCK_MONOTONIC,&b);double sec=(b.tv_sec-a.tv_sec)+1e-9*(b.tv_nsec-a.tv_nsec);
 printf("{\"calls\":%d,\"frames\":%u,\"classes\":%u,\"query_tokens\":%u,\"host_us_per_call\":%.6f,\"checksum\":%.9f}\n",n,T,C,M,1e6*sec/n,acc);free(p);return 0;
}
