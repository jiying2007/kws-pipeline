/* Arithmetic and stream contract only. Generated test vector, no research inputs. */
#include "pair.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
static pair_state state;
static float w[PAIR_WEIGHT_FLOATS], base[PAIR_SCORES];
static int16_t wave[6400];
static int calls, failed;
static unsigned want;
static void check(void *user, uint64_t time, const float *scores, unsigned mask)
{
    if (mask!=want || time!=8320) failed=1;
    for (int i=0; i<PAIR_SCORES; i++) {
        if (!isfinite(scores[i])) failed=1;
        if (user && scores[i]!=base[i]) failed=1;
        if (!user) base[i]=scores[i];
    }
    calls++;
}
int main(void)
{
    for (int j=0;j<6400;++j) wave[j]=(int16_t)((j*137)%2048-1024);
    for (int j=0;j<PAIR_SHARED;++j) w[j]=(float)(j%7-3)*.01f;
    w[PAIR_SHARED+PAIR_DIM]=.55f;
    w[PAIR_SHARED+14*PAIR_STRIDE-1]=.06f;
    for (int i=0;i<PAIR_DIM;++i)
        w[PAIR_SHARED+i]=(float)(i%9-4)*.0001f;
    pair_init(&state);
    want=1;
    pair_feed(&state,wave,6400,w,check,NULL);
    pair_drain(&state,w,check,NULL);
    if (calls!=1 || base[0]==.55f) return 1;
    for (int i=0;i<6400;++i) pair_feed(&state,wave+i,1,w,check,&state);
    pair_drain(&state,w,check,&state);
    if (calls!=2) return 2;
    w[PAIR_SHARED+PAIR_DIM]=.06f;
    w[PAIR_SHARED+14*PAIR_STRIDE-1]=.55f;
    want=2;
    pair_feed(&state,wave,6400,w,check,NULL);
    pair_drain(&state,w,check,NULL);
    w[PAIR_SHARED+14*PAIR_STRIDE-1]=NAN;
    want=0;
    pair_feed(&state,wave,6400,w,check,NULL);
    pair_drain(&state,w,check,NULL);
    for(int i=0;i<5;++i) pair_feed(&state,wave,6400,w,check,NULL);
    pair_drain(&state,w,check,NULL);
    memset(wave,0,sizeof wave);
    pair_feed(&state,wave,6400,w,check,NULL);
    pair_drain(&state,w,check,NULL);
    if (failed || calls!=4) return 3;
    printf("paired stream fixture PASS sizeof(state)=%zu weights=%zu\n",sizeof state,sizeof w);
    return 0;
}
