/* Deterministic signal tests, artificial task heads. No stored weights or speech. */
#include "guard.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>

static guard g;
static float weights[TOTAL_FLOATS];
static int16_t waveform[1000*PAIR_HOP];
static size_t length;
static unsigned cases;
static const size_t chunks[]={1,7,159,160,161,311,3200,3537,65536};
enum { MAX_EMITS=16 };
typedef struct {
    uint64_t clock[MAX_EMITS];
    float scores[MAX_EMITS][PAIR_SCORES];
    unsigned masks[MAX_EMITS],calls;
} trace;
static trace record;

#define ENSURE(cond) do { if(!(cond)) { \
    fprintf(stderr,"failed fixture case %u line %d: %s\n",cases+1,__LINE__,#cond); \
    exit(1); } } while(0)

static void emit(void *ctx,uint64_t time,const float scores[24],unsigned mask){
    trace *s=(trace *)ctx;
    ENSURE(s && s->calls<MAX_EMITS);
    s->clock[s->calls]=time;
    memcpy(s->scores[s->calls],scores,sizeof s->scores[0]);
    s->masks[s->calls++]=mask;
}

static void signal_run(int amplitude,size_t n){
    ENSURE(length+n<=sizeof waveform/sizeof waveform[0]);
    for(size_t i=0;i<n;i++)
        waveform[length++]=(int16_t)(amplitude*sin(6.283185307179586*(double)(i%16u)/16.0));
}

/* Uniform-RMS harmonic activity. No speech samples or learned parameters. */
static void harmonic(double f0,double f1,size_t n){
    ENSURE(length+n<=sizeof waveform/sizeof waveform[0]);
    double phase=0;
    for(size_t i=0;i<n;i++){
        double f=f0+(f1-f0)*(double)i/n;
        phase+=6.283185307179586*f/16000.0;
        waveform[length++]=(int16_t)(550.*sin(phase)+265.*sin(2*phase+.35)
                                      +110.*sin(3*phase+.55));
    }
}
static void noise_run(size_t n){
    ENSURE(length+n<=sizeof waveform/sizeof waveform[0]);
    uint32_t state=1234567;
    for(size_t i=0;i<n;i++){
        state=state*1664525u+1013904223u;
        waveform[length++]=(int16_t)((int)(state>>22)-512);
    }
}
static void exercise(unsigned expect,unsigned mask,uint64_t last,unsigned overflow){
    trace reference;
    memset(&reference,0,sizeof reference);
    guard_init(&g,weights,emit,&record);
    ENSURE(!g.overlong && !g.floor_updates && !g.finished && !g.accepted[0]);
    for(unsigned j=0;j<sizeof chunks/sizeof chunks[0];j++){
        memset(&record,0,sizeof record);
        for(size_t i=0;i<length;i+=chunks[j]){
            size_t n=length-i;
            guard_feed(&g,waveform+i,n<chunks[j]?n:chunks[j]);
        }
        guard_finish(&g);
        ENSURE(g.finished==j+1 && !g.s.samples && !g.pos && !g.floor);
        ENSURE(g.max_buffered_lag_samples<=19*PAIR_HOP);
        ENSURE(g.overlong==overflow*(j+1) && g.candidates==expect*(j+1));
        ENSURE(g.conflicts==(mask==3u?expect:0)*(j+1));
        ENSURE(g.accepted[0]==(mask&1?expect:0)*(j+1));
        ENSURE(g.accepted[1]==(mask&2?expect:0)*(j+1));
        ENSURE(record.calls==expect);
        for(unsigned k=0;k<record.calls;k++)ENSURE(record.masks[k]==mask);
        if(expect)ENSURE(record.clock[expect-1]==last);
        if(!j)memcpy(&reference,&record,sizeof record);
        else ENSURE(!memcmp(&record,&reference,sizeof record));
    }
    cases++;
    length=0;
}

int main(void){
    const size_t short_samples[]={2720,2721,2722,2880,3199,3200,3201,6400};
    _Static_assert(offsetof(guard,s)==0,"pair_state must be first");
    _Static_assert(sizeof(guard)<=31584+2048,"guard memory budget exceeded");
    weights[PAIR_SHARED+PAIR_DIM]=.8f;
    weights[TOTAL_FLOATS-1]=weights[TOTAL_FLOATS-2]=99.f;
    for(unsigned i=0;i<sizeof short_samples/sizeof short_samples[0];i++){
        signal_run(800,short_samples[i]);exercise(0,0,0,0);
    }
    signal_run(0,3200);signal_run(800,6400);exercise(0,0,0,0);
    signal_run(0,3200);signal_run(6000,24000);exercise(1,1,29120,0);
    signal_run(0,3200);signal_run(6000,24160);exercise(0,0,0,1);
    signal_run(0,3200);signal_run(6000,24160);signal_run(0,1920);
    signal_run(6000,6400);exercise(1,1,37600,1);
    for(unsigned i=0;i<2;i++){
        signal_run(i?500:0,3200);signal_run(500,3200);
        signal_run(8000,6400);signal_run(500,32000);
        signal_run(8000,6400);signal_run(500,32000);
        exercise(2,1,53120,0);
        ENSURE(g.last_floor>340 && g.last_floor<360);
    }
    signal_run(0,3200);signal_run(6000,6400);signal_run(0,1919);
    signal_run(6000,6400);exercise(2,1,19840,0);
    signal_run(0,3200);signal_run(6000,6400);signal_run(0,1920);
    signal_run(6000,6400);exercise(2,1,19840,0);
    signal_run(0,3200);signal_run(6000,6400);signal_run(0,1760);
    signal_run(6000,6400);exercise(1,1,19680,0);
    signal_run(300,3200);signal_run(8000,6400);signal_run(1000,32000);
    signal_run(8000,6400);signal_run(250,32000);exercise(2,1,49920,0);
    ENSURE(g.last_floor>165 && g.last_floor<185);
    signal_run(500,3200);signal_run(8000,6400);signal_run(1550,32000);
    signal_run(8000,6400);signal_run(1550,32000);exercise(0,0,0,1);
    /* Reject stable pitch as an estimate of the low-energy background. */
    harmonic(100.,100.,3199);exercise(1,1,5120,0);
    ENSURE(g.voiced_holds && !g.floor_updates);
    harmonic(100.,100.,3200);exercise(1,1,5120,0);
    ENSURE(g.voiced_holds && !g.floor_updates);
    harmonic(200.,200.,6400);exercise(1,1,8320,0);
    ENSURE(g.voiced_holds && !g.floor_updates);
    harmonic(300.,300.,6400);exercise(1,1,8320,0);
    ENSURE(g.voiced_holds && !g.floor_updates);
    harmonic(145.,195.,6400);exercise(1,1,8320,0);
    ENSURE(g.voiced_holds && !g.floor_updates);
    signal_run(6000,3200);harmonic(150.,150.,6400);
    exercise(1,1,11520,0);
    ENSURE(g.voiced_holds && !g.floor_updates);
    signal_run(200,3200);signal_run(6000,3200);harmonic(200.,200.,6400);
    exercise(1,1,14720,0);
    ENSURE(g.voiced_holds && g.last_floor>130 && g.last_floor<150);
    noise_run(6400);exercise(0,0,0,0);
    ENSURE(g.floor_updates && !g.voiced_holds);
    signal_run(6000,3200);noise_run(6400);signal_run(5000,3200);
    exercise(2,1,14720,0);
    ENSURE(g.floor_updates);
    weights[PAIR_SHARED+14*PAIR_STRIDE-1]=.7f;
    signal_run(8000,6400);exercise(1,3,8320,0);
    signal_run(0,3200);signal_run(6000,3199);exercise(1,3,8320,0);
    signal_run(0,3200);signal_run(6000,3200);exercise(1,3,8320,0);
    signal_run(0,3199);exercise(0,0,0,0);
    exercise(0,0,0,0);
    printf("guard fixture PASS cases=%u chunks=%zu bytes=%zu\n",
           cases,sizeof chunks/sizeof chunks[0],sizeof(guard));
    return 0;
}
