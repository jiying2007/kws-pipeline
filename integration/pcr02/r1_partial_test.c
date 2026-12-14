#define _POSIX_C_SOURCE 200809L
#include "r1_partial.h"
#include <time.h>
#include <stdio.h>
#define CHECK(e) do { if (!(e)) {fprintf(stderr,"line %d\n",__LINE__);return 1;} } while (0)
static int16_t data[2400];
static int16_t raw[1600*16];

static void feed(r1_partial *h, unsigned count) {
    int16_t block[400] = {0};
    for (unsigned i=0; i<count; i+=10) {
        for (unsigned j=0; j<10; ++j) block[240+16*j]=data[i+j];
        r1_partial_push(h,block);
    }
}

static int exhaustive(const r1_partial *h) {
    for (unsigned back=160; back<=280; back+=40) {
        for (unsigned lag=120; lag<=350; ++lag)
            if (r1_partial_match(h,back,lag)) return 1;
        for (unsigned lag=120; lag<350; ++lag)
            for (unsigned r=1; r<16; ++r)
                if (r1_partial_fraction(h,back,lag,r)) return 1;
    }
    return 0;
}

static int benchmark(void) {
    uint32_t seed=7;
    for (unsigned i=0; i<1600*16; ++i) {
        seed=1664525u*seed+1013904223u;
        raw[i]=(int16_t)((int)(seed>>16)-32768);
    }
    for (unsigned run=0; run<4; ++run) {
        r1_partial h={0};
        const int fast=run==1 || run==2;
        struct timespec a,b;
        for (unsigned j=0; j<110; ++j) r1_partial_push(&h,raw+160*j);
        CHECK(!clock_gettime(CLOCK_THREAD_CPUTIME_ID,&a));
        for (unsigned j=0; j<128; ++j) {
            r1_partial_push(&h,raw+160*(j%48+110));
            CHECK(!(fast ? r1_partial_repeat(&h) : exhaustive(&h)));
        }
        CHECK(!clock_gettime(CLOCK_THREAD_CPUTIME_ID,&b));
        printf("filtered=%d mean_ns=%lld\n",fast,
               ((long long)(b.tv_sec-a.tv_sec)*1000000000LL+b.tv_nsec-a.tv_nsec)/128);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc==2 && !strcmp(argv[1],"--bench")) return benchmark();
    CHECK(argc==1);
    r1_partial h = {0};
    feed(&h,2400);
    CHECK(h.valid==1024 && !r1_partial_repeat(&h));
    uint32_t seed=7;
    for (unsigned i=0;i<2400;++i) {
        seed=1664525u*seed+1013904223u;
        data[i]=(int16_t)((int)(seed>>16)-32768);
    }
    feed(&h,2400);
    CHECK(!r1_partial_repeat(&h));
#ifdef PCR02_R1_ROLL_SIGNS
    for (unsigned recent=0; recent<1024; recent+=8) {
        uint16_t history[8] = {0};
        for (unsigned lag=120; lag<=350; ++lag) {
            unsigned expected=0;
            for (unsigned j=0; j<15; ++j) {
                unsigned pos=(recent+1024-lag-8*j)%1024;
                if (h.samples[pos] > h.samples[(pos+1016)%1024]) expected |= 1u<<j;
            }
            CHECK(r1_roll_signs(&h,recent,lag,history)==expected);
        }
    }
#endif
    for (unsigned lag=120;lag<=350;lag+=230) {
        /* Back 200 ms, 120 differences use samples 2079 through 2199. */
        for (unsigned i=2079;i<2200;++i) data[i]=data[i-lag]/4;
        feed(&h,2400);
        CHECK(r1_partial_repeat(&h));
        h=(r1_partial){0};
        feed(&h,200);
        CHECK(!r1_partial_repeat(&h));
    }
    for (unsigned r=1; r<16; ++r) {
        h=(r1_partial){0};
        for (unsigned i=0; i<1600*16; ++i) {
            seed=1664525u*seed+1013904223u;
            raw[i]=(int16_t)((int)(seed>>16)-32768);
            if (i>=1260*16 && i<1420*16) raw[i]=raw[i-330*16-r]/2;
        }
        /* Pass complete 25 ms windows with overlapped history. */
        for (unsigned i=0; i<=1570; i+=10) r1_partial_push(&h,raw+16*i);
        CHECK(r1_partial_fraction(&h,180,330,r));
        CHECK(r1_partial_repeat(&h));
    }
    return 0;
}
