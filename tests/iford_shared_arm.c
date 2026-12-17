/* ARM/QEMU lifecycle and slot test with SDK types and fake IPU tensors. */
#ifdef IFORD_RESEARCH_CASCADE
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <string.h>
static FILE *open_fixture(const char *name, const char *mode) {
    if (strcmp(name, "/customer/kws-ipu-1214/r1_frontend.bin")) return NULL;
    return fopen("r1_frontend.bin", mode);
}
#define fopen open_fixture
static float verify_in[400*80], verify_out[2601*80];
static unsigned verified, detached, partial;
#ifdef IFORD_GATE47
static int repeat_logit47;
#endif
#ifdef IFORD_GATE42
static int stall;
#endif
#endif
#include "../integration/iford/shared_kws.c"
#include <assert.h>
static unsigned destroys, calls, devices, second;
#ifdef IFORD_GATE43
static float cache43[2][4][11*128], x43[4000], y43[26010];
static unsigned stream_destroyed,feedback43;
#endif
static atomic_int hold_open, entered;
static float input[HISTORY], features[FEATURES], scores[LOGITS], history[HISTORY];
MI_S32 __real_MI_IPU_CreateCHN(MI_IPU_CHN *id, MI_IPUChnAttr_t *a,
                               SerializedReadFunc f, char *p) {
    (void)a; (void)f;
    if (p && atomic_load(&hold_open)) {
        atomic_store(&entered, 1);
        while (atomic_load(&hold_open)) sched_yield();
    }
    *id = p ? 1 : 0;
#ifdef IFORD_RESEARCH_CASCADE
    if (p && strstr(p, "fsmn.img")) *id = 2;
#ifdef IFORD_GATE43
    if (p && strstr(p,"stream43.img")) *id=3;
#endif
#endif
    return 0;
}
MI_S32 __real_MI_IPU_DestroyDevice(void) { assert(!active); devices++; return 0; }
MI_S32 MI_IPU_DestroyCHN(MI_IPU_CHN id) {
#ifdef IFORD_GATE43
    if (id==3) { ++stream_destroyed; return 0; }
#endif
#ifdef IFORD_RESEARCH_CASCADE
    if (id == 2) { detached++; return 0; }
    assert(detached == destroys+1);
#endif
    assert(id == 1); destroys++; return 0;
}
static void shape(MI_IPU_TensorDesc_t *t, unsigned w, unsigned c) {
    t->u32TensorDim = 4;
    t->eElmFormat = MI_IPU_FORMAT_FP32;
    t->eLayoutType = E_IPU_LAYOUT_TYPE_NHWC;
    t->u32TensorShape[0] = t->u32TensorShape[1] = 1;
    t->u32TensorShape[2] = w;
    t->u32TensorShape[3] = c;
    t->s32AlignedBufSize = 4*w*c;
}
MI_S32 MI_IPU_GetInOutTensorDesc(MI_IPU_CHN id, MI_IPU_SubNet_InputOutputDesc_t *d) {
#ifdef IFORD_GATE43
    if (id==3) {
        d->u32InputTensorCount=d->u32OutputTensorCount=5;
        shape(d->astMI_InputTensorDescs,10,400);
        shape(d->astMI_OutputTensorDescs,10,2601);
        for (unsigned i=1;i<=4;i++) {
            shape(d->astMI_InputTensorDescs+i,11,128);
            shape(d->astMI_OutputTensorDescs+i,11,128);
        }
        return 0;
    }
#endif
#ifdef IFORD_RESEARCH_CASCADE
    if (id == 2) {
        d->u32InputTensorCount = d->u32OutputTensorCount = 1;
        shape(d->astMI_InputTensorDescs, 80, 400);
        shape(d->astMI_OutputTensorDescs, 80, 2601);
        return 0;
    }
#endif
    assert(id == 1);
    d->u32InputTensorCount = d->u32OutputTensorCount = 2;
    shape(d->astMI_InputTensorDescs, INPUT_FRAMES, 32);
    shape(d->astMI_InputTensorDescs+1, CACHE_FRAMES, 64);
    shape(d->astMI_OutputTensorDescs, 2, OUTPUT_CLASSES);
    shape(d->astMI_OutputTensorDescs+1, CACHE_FRAMES, 64);
    return 0;
}
MI_S32 MI_IPU_GetInputTensors(MI_IPU_CHN id, MI_IPU_TensorVector_t *v) {
#ifdef IFORD_GATE43
    if (id==3) {
        v->u32TensorCount=5;
        v->astArrayTensors[0].ptTensorData[0]=x43;
        for (unsigned i=1;i<=4;i++) v->astArrayTensors[i].ptTensorData[0]=cache43[0][i-1];
        return 0;
    }
#endif
#ifdef IFORD_RESEARCH_CASCADE
    if (id == 2) {
        v->u32TensorCount = 1;
        v->astArrayTensors[0].ptTensorData[0] = verify_in;
        return 0;
    }
#endif
    assert(id == 1);
    v->u32TensorCount = 2;
    v->astArrayTensors[0].ptTensorData[0] = features;
    v->astArrayTensors[1].ptTensorData[0] = input;
    return 0;
}
MI_S32 MI_IPU_GetOutputTensors(MI_IPU_CHN id, MI_IPU_TensorVector_t *v) {
#ifdef IFORD_GATE43
    if (id==3) {
        v->u32TensorCount=5;
        v->astArrayTensors[0].ptTensorData[0]=y43;
        for (unsigned i=1;i<=4;i++) v->astArrayTensors[i].ptTensorData[0]=cache43[1][i-1];
        return 0;
    }
#endif
#ifdef IFORD_RESEARCH_CASCADE
    if (id == 2) {
        v->u32TensorCount = 1;
        v->astArrayTensors[0].ptTensorData[0] = verify_out;
        return 0;
    }
#endif
    assert(id == 1);
    v->u32TensorCount = 2;
    v->astArrayTensors[0].ptTensorData[0] = scores;
    v->astArrayTensors[1].ptTensorData[0] = history;
    return 0;
}
MI_S32 MI_IPU_PutInputTensors(MI_IPU_CHN id, MI_IPU_TensorVector_t *v) {
#ifdef IFORD_GATE43
    if (id==3) return 0;
#endif
#ifdef IFORD_RESEARCH_CASCADE
    if (id == 2) return 0;
#endif
    (void)v; assert(id == 1); return 0;
}
MI_S32 MI_IPU_PutOutputTensors(MI_IPU_CHN id, MI_IPU_TensorVector_t *v) {
    return MI_IPU_PutInputTensors(id, v);
}
MI_S32 MI_SYS_FlushInvCache(void *p, MI_U32 n) { assert(p && n); return 0; }
MI_S32 MI_IPU_Invoke(MI_IPU_CHN id, MI_IPU_TensorVector_t *i, MI_IPU_TensorVector_t *o) {
#ifdef IFORD_GATE43
    if (id==3) {
        for (unsigned k=0;k<4;k++) {
            assert(cache43[0][k][0]==(stream_state.chunks ? (float)(k+1) : 0.f));
            cache43[1][k][0]=(float)(k+1);
        }
        feedback43+=stream_state.chunks!=0;
        return 0;
    }
#endif
#ifdef IFORD_RESEARCH_CASCADE
    if (id == 2) {
        if (!pending.blocks) {
            memset(verify_out, 0, sizeof verify_out);
            return 0;
        }
        ++verified;
#ifdef IFORD_GATE42
        if (stall<0) return -1;
        if (stall) nanosleep(&(struct timespec){0,170000000},NULL);
#endif
#ifdef IFORD_GATE41
        if (!second) {
            memset(verify_out,0,sizeof verify_out);
#ifdef IFORD_GATE47
            if (repeat_logit47) {
                for (unsigned j=0;j<80;j++) verify_out[j*2601]=12.f;
                for (unsigned j=0;j<4;j++) {
                    unsigned start=(1+j*5)*2601;
                    verify_out[start]=0;
                    verify_out[start+(j%2?2093:1462)]=(float)repeat_logit47;
                }
                return 0;
            }
#endif
            const unsigned ids[]={1027,1401,1462,2093};
            /* Keep the keyword in the most recent 20 FSMN frames as the
             * initially short PCM window grows on consecutive scans. */
            unsigned n=pending.filled>=720 ? (pending.filled-720)/480+1 : 0;
            unsigned start=n>20 ? n-20 : 0;
            for (unsigned j=0;j<4;j++) verify_out[2601*(start+j*5+1)+ids[j]]=12.f;
            return 0;
        }
#endif
        verify_out[1027] = verify_out[2601+1401] = 1;
        verify_out[5202+1462] = verify_out[7803+2093] = 1;
        return 0;
    }
#ifdef IFORD_WORD35
    (void)i; (void)o;
    memset(scores,0,sizeof scores);
    if (second) scores[second]=scores[OUTPUT_CLASSES+second]=partial ? 1.f : 8.f;
#ifdef IFORD_GATE55
    if (second) scores[8+second]=scores[OUTPUT_CLASSES+8+second]=partial ? 1.f : 8.f;
#endif
    ++calls;
    return 0;
#endif
    if (partial) {
        memset(scores, 0, sizeof scores);
        if (partial == 1) scores[1] = scores[OUTPUT_CLASSES+2] = 10;
        if (partial == 5) scores[OUTPUT_CLASSES+4] = 10;
        ++partial;
        return 0;
    }
#endif
    (void)i; (void)o; assert(id == 1);
    memset(scores, 0, sizeof scores);
    unsigned token = second || calls % 2 ? 3 : 1;
    scores[token] = scores[token+OUTPUT_CLASSES+1] = 10;
#ifdef IFORD_RESEARCH_CASCADE
    if (calls % 3 == 1) scores[OUTPUT_CLASSES+4] = 0;
    if (calls % 3 == 2) {
        memset(scores, 0, sizeof scores);
        scores[OUTPUT_CLASSES+4] = 10;
    }
    if (second) {
        memset(scores, 0, sizeof scores);
        scores[calls % 3 == 1 ? 4 : 3] = 10;
        if (calls % 3 == 2) scores[OUTPUT_CLASSES+4] = 10;
    }
#endif
    calls++;
    return 0;
}
#if defined(IFORD_RESEARCH_CASCADE) && (!defined(IFORD_WORD35) || defined(IFORD_FBANK47))
static void verify_windows(void) {
    /* Compare across early startup, partial wrap and multiple ring wraps. */
    static float whole[80*400], chunks[80*400];
    uint32_t seed = 43;
    const unsigned history[] = {1, 54, 61, 76, 94, 119, 139};
    for (unsigned h=0; h<sizeof history/sizeof history[0]; ++h) for (unsigned delay=6; delay<=12; delay+=2) {
        clear_history();
        assert(!staged);
        for (unsigned i=1; i<=history[h]+delay; ++i) {
            int16_t input[CASCADE_BLOCK];
            for (unsigned j=0; j<CASCADE_BLOCK; ++j) {
                seed = 1664525u*seed + 1013904223u;
                input[j] = (int16_t)(seed>>16);
            }
            cascade_push(&pending,input,NULL,0);
            if (i<history[h]) continue;
            unsigned left = history[h]+delay-i;
            int n = stage_window(left, left ? NULL : chunks);
            assert(n>=0);
            if (!left) {
                static int16_t expected_pcm[CASCADE_WINDOW];
                size_t size = cascade_copy(&pending,expected_pcm);
                assert(n>0 && !staged);
                assert(n==window_features((unsigned char *)expected_pcm,size*2,table,whole));
                assert(!memcmp(whole,chunks,n*400*sizeof(float)));
            }
        }
        assert(stage_window(10,NULL)>=0 && staged);
    }
    clear_history();
#ifdef IFORD_FBANK47
    for (unsigned run=0;run<2;run++) {
        clear_history();
        assert(!w47.reused && !w47.computed);
        for (unsigned i=1;i<=180;i++) {
            int16_t block47[640];
            for (unsigned j=0;j<640;j++) {
                seed=1664525u*seed+1013904223u;
                block47[j]=(int16_t)(seed>>16);
            }
            cascade_push(&pending,block47,NULL,0);
            unsigned left=(15-i%15)%15;
            if (left>6) continue;
            int n=stage_window(left,left?NULL:chunks);
            assert(n>=0);
            if (!left) {
                static int16_t ref47[CASCADE_WINDOW];
                size_t count=cascade_copy(&pending,ref47);
                assert(n==window_features((unsigned char *)ref47,count*2,table,whole));
                assert(!memcmp(whole,chunks,n*400*sizeof(float)));
            }
        }
        fprintf(stderr,"cache47 run=%u computed=%u reused=%u\n",run,w47.computed,w47.reused);
        assert(w47.reused>w47.computed);
    }
    clear_history();
#endif
}
#endif
#ifdef IFORD_WORD35
int main(void) {
    MI_IPU_CHN vision;
    int16_t x[640]={0};
    shared_result r;
    assert(shared_kws_open()==-1);
    assert(!__wrap_MI_IPU_CreateCHN(&vision,NULL,NULL,NULL));
    assert(shared_kws_open()==1);
    assert(!verify_silence());
#ifdef IFORD_GATE56
    /* A weak independent K2 pair may request review, never bypass its 70% cutoff. */
    {
        word35_state test56={0};
        float pair[22]={0},p=0;
        pair[10]=pair[21]=1.f;
        assert(!word35_step(&test56,pair,&p));
        assert(test56.word==2 && test56.peak>=.50f && test56.peak<.70f);
        memset(pair,0,sizeof pair);
        for (int i=0;i<5;i++) assert(!word35_step(&test56,pair,&p));
        assert(word35_step(&test56,pair,&p)==2 && p>=.50f && p<.70f);
    }
#endif
#ifdef IFORD_GATE49
    confirm49 test49={0};
    unsigned branch49=0;
    float v49=0, path49[]={.58f,0}, zero49[]={0,0};
    path49[0]=PATH49_MIN;
    assert(!step49(&test49,1,path49,NULL,limits,&branch49,&v49));
    check49(&test49,7,zero49,(float[]){.51f,.2f});
    assert(step49(&test49,7,NULL,NULL,limits,&branch49,&v49)==1 && branch49==1);
    assert(!step49(&test49,8,NULL,NULL,limits,&branch49,&v49));
    assert(!step49(&test49,14,path49,NULL,limits,&branch49,&v49));
    check49(&test49,15,(float[]){0,.8f},(float[]){.9f,.1f});
    assert(!step49(&test49,15,NULL,NULL,limits,&branch49,&v49));
    assert(step49(&test49,22,NULL,(float[]){0,1},limits,&branch49,&v49)==2 && branch49==2);
    assert(!step49(&test49,23,NULL,(float[]){0,1},(float[]){.5f,.71f,.6f,.5f},&branch49,&v49));
#ifdef IFORD_GATE50
    float both50[]={.98f,.01f}, soft50[]={.40f,0};
    assert(step49(&test49,24,soft50,both50,limits,&branch49,&v49)==1 && branch49==3);
    assert(!step49(&test49,25,NULL,both50,limits,&branch49,&v49));
    assert(!step49(&test49,26,(float[]){.39f,.41f},both50,limits,&branch49,&v49));
    assert(!step49(&test49,27,soft50,both50,(float[]){.51f,.7f,.6f,.5f},&branch49,&v49));
    assert(step49(&test49,28,(float[]){0,.41f},(float[]){0,.99f},limits,&branch49,&v49)==2);
#endif
#endif
#ifdef IFORD_GATE48
    float probs[10][5]={{0}},state48[2][3]={{0}},scores48[2],value48=0;
    probs[8][3]=probs[9][4]=1;
    step48(state48,probs,scores48);
    assert(!scores48[0] && !scores48[1]);
    memset(probs,0,sizeof probs);
    probs[0][3]=probs[1][4]=1;
    step48(state48,probs,scores48);
    assert(select48(scores48,limits,&value48)==2 && value48==1);
    assert(!select48(scores48,(float[]){.5f,.7f,.6f,.51f},&value48));
#endif
#ifdef IFORD_FBANK47
    verify_windows();
#endif
    for (unsigned i=0;i<96;++i) {
        second=i<30 ? 1 : 2;
        partial=i>=60;
        assert(!shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC),0,&r));
        assert(calls==i+1);
        assert(r.word==(i==6 || i==21 ? 1u : i==36 || i==51 ? 2u : 0u));
        if (r.word) assert(r.end==(i+1)*640 && r.confidence>.99f);
    }
    assert(verified==2 && checks==2);
#ifdef IFORD_GATE43
    assert(stream_active && feedback43>5 && stream_state.chunks==12);
#ifdef IFORD_GATE44
    assert(skip_opportunistic(3,H41_SCAN,60000001));
#ifdef IFORD_GATE47
    float hard47[]={0,.699f}, soft47[]={0,.616f};
    assert(repeat47(H41_SCAN,hard47,soft47,limits)==hard47[1]);
    assert(!repeat47(H41_BASE,hard47,soft47,limits));
    assert(!repeat47(H41_SCAN,hard47,(float[]){0,.599f},limits));
    assert(!repeat47(H41_SCAN,hard47,(float[]){0,.9f},limits));
    assert(!repeat47(H41_SCAN,hard47,soft47,(float[]){.5f,.7f,.6f,.51f}));
    assert(!repeat47(H41_SCAN,(float[]){.7f,.699f},soft47,limits));
#endif
    assert(!skip_opportunistic(3,H41_SCAN,60000000));
    assert(!skip_opportunistic(1,H41_LEARNED,130000000));
    assert(!skip_opportunistic(2,H41_BASE,130000000));
    float pairs44[32][2]={{.25f,0}}, value44=0;
    assert(agree44((float[]){.55f,.3f},pairs44,&value44)==1 && value44==.55f);
    assert(!agree44((float[]){.54f,.3f},pairs44,&value44));
    assert(!agree44((float[]){.55f,.8f},pairs44,&value44));
    pairs44[31][1]=.35f;
    assert(agree44((float[]){.55f,.8f},pairs44,&value44)==2);
    float old44=limits[3];
    limits[3]=.85f;
    assert(!agree44((float[]){.55f,.8f},pairs44,&value44));
    limits[3]=old44;
#ifdef IFORD_GATE44B
    heads41 repeat_test={0};
    pairs44[31][1]=.505f;
    repeat_observe(&repeat_test,0,8,pairs44,(float[]){.03f,.346f});
    assert(!repeat_agrees(&repeat_test,8,limits));
    repeat_observe(&repeat_test,1,23,pairs44,(float[]){.004f,.576f});
    assert(repeat_agrees(&repeat_test,23,limits));
    assert(!repeat_agrees(&repeat_test,24,limits));
    repeat_observe(&repeat_test,1,24,pairs44,(float[]){.004f,.576f});
    assert(!repeat_agrees(&repeat_test,24,limits));
    repeat_observe(&repeat_test,0,25,pairs44,(float[]){.04f,.30f});
    assert(repeat_agrees(&repeat_test,25,limits));
    repeat_observe(&repeat_test,0,26,pairs44,(float[]){.04f,.299f});
    assert(!repeat_agrees(&repeat_test,26,limits));
#endif
#endif
#endif
    assert(!shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC),1,&r));
    assert(word_state.frame==2 && pending.blocks==1 && !r.word);
#ifdef IFORD_GATE41
    second=0;
    for (unsigned i=0;i<640;i++) x[i]=640;
    for (unsigned i=0;i<15;i++) {
        assert(!shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC),!i,&r));
        assert(r.word==(i==14 ? 1u : 0u));
    }
    assert(word_state.heads.scans==1 && word_state.heads.learned==0);
    assert(word_state.heads.source==H41_SCAN && r.confidence>.99f);
#ifdef IFORD_GATE47
    /* Same four CTC onsets and hard match. Only the posterior support differs. */
    for (repeat_logit47=9;repeat_logit47<=10;repeat_logit47++) {
        for (unsigned i=0;i<15;i++) {
            assert(!shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC),i==0,&r));
            assert(r.word==(i==14 && repeat_logit47==10 ? 2u : 0u));
        }
        assert(word_state.heads.hard_max[1]>.9f);
        assert((word_state.heads.soft_max[1]>=.60f)==(repeat_logit47==10));
    }
    repeat_logit47=0;
#endif
    assert(!shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC),1,&r));
    assert(!word_state.heads.scans && !word_state.heads.last[0]);
#ifdef IFORD_GATE42
    float absent[2]={0}, y[2]={.8f,.1f}, score=0;
    unsigned source=H41_SCAN;
    assert(h42_select(3,&source,absent,y,limits,&score)==1 && score==.8f);
    assert(source==H42_SCAN_SOFT);
    source=H41_BASE;
    assert(h42_select(2,&source,(float[]){.7f,0},y,limits,&score)==1);
    assert(source==H42_CORRECTED && score==.7f);
    assert(!h42_select(2,&source,(float[]){.7f,.1f},y,limits,&score));
    source=H41_SCAN;
    assert(!h42_select(3,&source,absent,y,(float[]){0,0,.9f,.9f},&score));
    stall=1;
    for (unsigned i=1;i<15;i++) {
        assert(!shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC),0,&r));
        assert(!r.word);
    }
    assert(late_run==1 && active && attached);
    stall=0;
    for (unsigned i=0;i<15;i++) {
        assert(!shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC),0,&r));
        assert(r.word==(i==14));
    }
    assert(!late_run);
#ifdef IFORD_GATE42B
    unsigned prior_calls=calls;
    assert(!shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC)-260000000,0,&r));
    assert(!shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC)-220000000,0,&r));
    assert(skipped_input==2 && prior_calls==calls && !r.word);
    assert(!shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC),0,&r));
    assert(!skipped_input && !late_run && pending.blocks==1 && word_state.frame==2);
    assert(!word_state.heads.last[0] && !r.word && active && attached);
#endif
    for (unsigned i=0;i<5;i++) {
        int rc=shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC)-190000000,0,&r);
        assert((rc!=0)==(i==4) && !r.word);
    }
    assert(shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC)-330000000,0,&r));
    stall=-1;
    unsigned before=verified;
    for (unsigned i=0;i<15 && verified==before;i++) {
        int rc=shared_kws_feed(x,sizeof x,nanos(CLOCK_MONOTONIC),!i,&r);
        assert((rc!=0)==(verified!=before) && !r.word);
    }
    assert(verified==before+1);
#endif
#endif
    shared_kws_close();
    assert(!__wrap_MI_IPU_DestroyDevice() && detached==1 && destroys==1);
#ifdef IFORD_GATE43
    assert(stream_destroyed==1 && !stream_active);
#endif
}
#else
int main(void) {
#ifdef IFORD_RESEARCH_CASCADE
#ifdef IFORD_WO_HEAD_TRIAL
    for (unsigned mode=0; mode<5; ++mode) {
        unsigned char events[20];
        float scores[20];
        memset(verify_out,0,sizeof verify_out);
        verify_out[1027] = verify_out[10*2601+1462] = 4;
        verify_out[5*2601+1401] = mode==1 ? 2.f : 1.5f;
        verify_out[15*2601+2093] = mode==2 ? 1.f : .5f;
        if (mode==3) verify_out[16*2601+2093] = 3;
        assert(!window_scored(verify_out,mode==4 ? 16 : 20,events,scores));
        assert(events[15]==(mode ? 1 : 0));
        assert(!window_scored(verify_out,20,events,NULL) && events[15]==1);
    }
    for (unsigned mode=0; mode<5; ++mode) {
        unsigned char events[20];
        float scores[20];
        memset(verify_out,0,sizeof verify_out);
        verify_out[1462] = verify_out[5*2601+2093] = verify_out[10*2601+1462] = 4;
        verify_out[6*2601+1600] = mode==1 ? 2.f : .5f;
        verify_out[15*2601+2093] = .5f;
        verify_out[16*2601+2093] = mode==2 ? 2.f : 4;
        verify_out[17*2601+(mode==3 ? 1600 : 2093)] = 4;
        assert(!window_scored(verify_out,mode==4 ? 17 : 20,events,scores));
        assert(events[15]==(mode==0 ? 2 : 0));
        if (!mode) assert(fabsf(scores[15]-.7310586f)<.00001f);
    }
#endif
#ifdef IFORD_WINDOW_TRIAL
    for (unsigned mode=0; mode<4; ++mode) {
        unsigned char events[24];
        float values[24];
        memset(verify_out,0,sizeof verify_out);
        verify_out[1462] = verify_out[5*2601+2093] = 4;
        verify_out[(mode==1 ? 9 : 7)*2601+2093] = 4;
        verify_out[13*2601+1462] = mode==2 ? .5f : 4;
        verify_out[19*2601+2093] = mode==3 ? 0 : 4;
        assert(!window_scored(verify_out,24,events,values));
        assert(events[19]==(mode ? 0 : 2));
    }
    for (unsigned mode=0; mode<3; ++mode) {
        unsigned char events[20];
        float values[20];
        memset(verify_out,0,sizeof verify_out);
        verify_out[1027]=verify_out[5*2601+1401]=verify_out[15*2601+2093]=4;
        verify_out[10*2601+1462]=.2f;
        verify_out[11*2601+1462]=mode==1 ? 2.f : 4.f;
        if (mode==2) verify_out[11*2601+1600]=2.f;
        assert(!window_scored(verify_out,20,events,values));
        assert(events[15]==1 && (values[15]>.6f)==(mode==0));
    }
#endif
    for (unsigned word=1; word<=2; ++word) {
        unsigned char events[20];
        float confidence[20];
        unsigned prefix = 0;
        memset(verify_out, 0, sizeof verify_out);
        verify_out[word==1 ? 1027 : 1462] = 4;
        verify_out[5*2601+(word==1 ? 1401 : 2093)] = 4;
        verify_out[10*2601+1462] = 4;
        assert(!window_scored_tail(verify_out, 16, events, confidence, &prefix));
        assert(prefix == word && !events[10]);
        assert(!window_scored_tail(verify_out, 17, events, confidence, &prefix));
        assert(!prefix);
        verify_out[15*2601+2093] = 4;
        assert(!window_scored_tail(verify_out, 16, events, confidence, &prefix));
        assert(!prefix && events[15] == word);
    }
#ifdef IFORD_SEQUENCE_TRIAL
    /* Two subdominant vowel frames contribute to the same sequence.
     * An emitted competitor or an absent first vowel cannot pass. */
    for (unsigned mode=0;mode<3;++mode) {
        unsigned char events[20];
        float confidence[20];
        for (unsigned i=0;i<20;++i) {
            for (unsigned j=0;j<2601;++j) verify_out[i*2601+j]=-20.f;
            verify_out[i*2601]=0;
        }
        verify_out[1462]=verify_out[10*2601+1462]=verify_out[15*2601+2093]=8;
        for (unsigned i=4;i<=5;++i) {
            verify_out[i*2601+2093]=mode==2 ? -20.f : -2.6f;
            verify_out[i*2601+955]=mode==1 ? 4.f : -3.f;
        }
        assert(!window_scored(verify_out,20,events,confidence));
        assert(events[15]==(mode ? 0 : 2));
        assert(!window_scored(verify_out,20,events,NULL) && !events[15]);
    }
#endif
#ifdef IFORD_SOFT_TRIAL
    for (unsigned mode=0;mode<5;++mode) {
        unsigned char events[20];
        float confidence[20];
        memset(verify_out,0,sizeof verify_out);
        verify_out[1462]=4;
        verify_out[5*2601]=10;
        verify_out[5*2601+2093]=mode==1 ? 1 : 5;
        if (mode==2) verify_out[6*2601+955]=3;
        if (mode!=3) verify_out[10*2601+1462]=4;
        if (mode!=4) verify_out[15*2601+2093]=4;
        assert(!window_scored(verify_out,20,events,confidence));
        assert(events[15]==(mode ? 0 : 2));
        if (!mode) assert(confidence[15]>.5f && confidence[15]<1);
        assert(!window_scored(verify_out,20,events,NULL) && !events[15]);
    }
#endif
#if defined(IFORD_DIP_TRIAL) && defined(IFORD_K2_REPEAT_TRIAL)
    for (unsigned mode=0; mode<8; ++mode) {
        unsigned char events[20];
        float confidence[20];
        memset(verify_out, 0, sizeof verify_out);
        verify_out[1462] = mode==1 ? 2.f : 4.f;
        verify_out[5*2601] = mode==2 ? 4.f : 2.f;
        verify_out[5*2601+2093] = mode==3 ? 0.f : 1.f;
        if (mode==4) verify_out[5*2601+955] = 1.f;
        verify_out[10*2601+1462] = mode==5 ? 1.f : 4.f;
        verify_out[15*2601+2093] = 4.f;
        verify_out[16*2601+2093] = mode==6 ? 2.f : 4.f;
        assert(!window_scored(verify_out,mode==7 ? 16 : 17,events,confidence));
        assert(events[15]==(mode ? 0 : 2));
        assert(!window_scored(verify_out,17,events,NULL) && !events[15]);
    }
#endif
    /* Preserve ordinary greedy decoding. Only the scored trial may
     * tolerate one weak first wo, with both xiao and final wo intact. */
    for (unsigned mode=0; mode<7; ++mode) {
        unsigned char events[20];
        float confidence[20];
        unsigned prefix = 0;
        memset(verify_out, 0, sizeof verify_out);
        verify_out[1462] = mode==1 ? 1.99f : 4;
        verify_out[5*2601+1600] = mode==2 ? 1.5f : .5f;
        verify_out[10*2601+1462] = mode==3 ? 1.99f : 3;
        unsigned end = mode==4 ? 12 : 15;
        if (mode!=5) verify_out[end*2601+(mode==6 ? 1601 : 2093)] = 4;
        assert(!window_scored_tail(verify_out,16,events,confidence,&prefix));
#ifdef IFORD_K2_REPEAT_TRIAL
        assert(events[end]==(mode==0 ? 2 : 0));
        assert(prefix==(mode==5 ? 2u : 0u));
        if (!mode) assert(fabsf(confidence[end]-.7310586f)<.00001f);
#else
        assert(!events[end] && !prefix);
#endif
        assert(!window_scored(verify_out,16,events,NULL) && !events[end]);
    }
    for (unsigned mode=0; mode<8; ++mode) {
        unsigned char events[20];
        float confidence[20];
        memset(verify_out, 0, sizeof verify_out);
        verify_out[1027] = verify_out[3*2601+1401] = 3;
        verify_out[5*2601+(mode==3 ? 2093 : 1600)] = mode==1 ? 2.f : .5f;
        if (mode==2) verify_out[6*2601+1600] = .5f;
        if (mode==4) verify_out[7*2601+1601] = .5f;
        if (mode!=5) verify_out[(mode==6 ? 16 : 8)*2601+1462] = mode==7 ? .99f : 2;
        verify_out[19*2601+2093] = 3;
        assert(!window_scored(verify_out, 20, events, confidence));
        assert(events[19] == (mode==0));
        if (!mode) assert(fabsf(confidence[19]-.880797f)<.00001f);
        else assert(!confidence[19]);
        assert(!window_scored(verify_out, 20, events, NULL) && !events[19]);
    }
#ifdef IFORD_K2_REPEAT_TRIAL
    const unsigned gaps[][3] = {{2,7,9},{3,7,9},{4,13,4},{4,12,4}};
    for (unsigned mode=0; mode<4; ++mode) {
        const float thresholds[] = {.6f,.53f};
        r5_decoder d = {0};
        for (unsigned j=0; j<4; ++j) {
            float row[5] = {0};
            row[3+j%2] = 10.f;
            if (j) d.frame += gaps[mode][j-1]-1;
            assert(r5_scored(&d,row,thresholds,NULL)==(j==3 && mode%2 ? 2u : 0u));
        }
        assert(d.reason==(mode%2 ? R5_NONE : R5_TIMING));
    }
#endif
    for (unsigned mode=0; mode<3; ++mode) {
        const float thresholds[] = {.6f,.53f};
        r5_decoder d = {0};
        unsigned at[] = {0, 2, mode==1 ? 5u : 4u, 8};
        for (unsigned i=0; i<=8; ++i) {
            float logits[5] = {0};
            for (unsigned j=0; j<4; ++j)
                if (i==at[j]) logits[3+j%2] = mode==2 ? 10.f : 2.2f;
            assert(r5_scored(&d, logits, thresholds, NULL) == (mode && i==8 ? 2u : 0u));
        }
        if (!mode) assert(d.reason==R5_TIMING);
    }
#endif
    for (int mode=0; mode<5; ++mode) {
        const float weak_xiao[] = {0,-12,-12,.1f,-12};
        const float xiao[] = {0,0,0,10,0};
        const float wo[] = {0,0,0,0,10};
        const float blank[] = {10,0,0,0,0};
        const float thresholds[] = {.6f,mode==3 ? .8f : .53f};
        r5_decoder d = {0};
        float value = 0;
        assert(!r5_scored(&d, weak_xiao, thresholds, NULL));
        assert(!r5_scored(&d, mode==1 ? blank : xiao, thresholds, NULL));
        assert(!r5_scored(&d, mode==1 ? blank : mode==2 ? weak_xiao : xiao, thresholds, NULL));
        assert(!r5_scored(&d, wo, thresholds, NULL));
        assert(!r5_scored(&d, wo, thresholds, NULL));
        assert(!r5_scored(&d, mode==4 ? weak_xiao : xiao, thresholds, NULL));
        assert(!r5_scored(&d, xiao, thresholds, NULL));
        assert(!r5_scored(&d, xiao, thresholds, NULL));
        assert(r5_scored(&d, wo, thresholds, &value) == (mode==0 ? 2u : 0u));
        if (!mode) assert(value > .75f && value < .77f && d.at[0]==0);
    }
    MI_IPU_CHN vision;
    int16_t x[640] = {0};
    shared_result r;
    assert(shared_kws_open() == -1);
    assert(!__wrap_MI_IPU_CreateCHN(&vision, NULL, NULL, NULL) && vision == 0);
    assert(shared_kws_open() == 1 && shared_kws_open() == -1);
#ifdef IFORD_RESEARCH_CASCADE
    prepared = 1;
    assert(shared_kws_feed(x, sizeof x, nanos(CLOCK_MONOTONIC), 0, &r));
    assert(shared_kws_open() == 1 && !prepared);
    assert(!verify_silence() && !pending.filled && !pending.blocks);
    verify_windows();
    float trial[4] = {0};
    assert(!parse_limits("55 60 100 70\n", 13, trial));
    assert(trial[0] == .55f && trial[2] == 1.f);
    const char *bad[] = {"", "50 50 50", "49 50 50 50", "50 50 50 101",
                         "50 50 50 50 50", "nan 50 50 50", "55 55 55 55!"};
    for (unsigned i=0; i<sizeof bad/sizeof *bad; ++i)
        assert(parse_limits(bad[i], strlen(bad[i]), trial) < 0 && trial[0] == .55f);
#endif
    assert(shared_kws_feed(x, sizeof x, nanos(CLOCK_MONOTONIC)-170000000, 0, &r));
    for (unsigned attempt = 0; attempt < 3; ++attempt) {
        second = attempt != 1; /* K2 first, then K1, then K2 again. */
        calls = 0;
        unsigned blocks = 3;
#ifdef IFORD_RESEARCH_CASCADE
        ++blocks;
#endif
        for (unsigned i = 0; i < blocks; i++) {
            assert(!shared_kws_feed(x, sizeof x, nanos(CLOCK_MONOTONIC), !i, &r));
            assert(r.word == (i+1 == blocks ? second+1 : 0));
        }
        assert(r.end == (blocks == 3 ? 1360 : 2000));
        assert(r.confidence > .99f && r.confidence <= 1.f);
    }
#ifdef IFORD_RESEARCH_CASCADE
    assert(!verified);
    /* Inclusive ratio and 480 ms boundary, and both adjacent fast cases. */
    for (unsigned mode=0; mode<4; ++mode) {
        r5_decoder direct = {0}, legacy = {0};
        unsigned times[] = {0, mode==3 ? 6 : 8, mode==1 ? 19 : 20, mode==3 ? 29 : 32};
        if (mode==2) times[2]++;
        for (unsigned i=0; i<4; ++i) {
            float row[5] = {0};
            row[i+1] = 10.f;
            legacy.frame = direct.frame = times[i];
            assert(r5_accept(&legacy, row) == (i==3));
            assert(r5_scored(&direct, row, limits, NULL) == (i==3 && mode!=0));
        }
        assert(direct.reason == (mode ? R5_NONE : R5_TIMING));
        assert(direct.proposed == 1 && (mode || !direct.next[1]));
    }
    for (unsigned word=1; word<=2; ++word) {
        r5_decoder legacy = {0}, split = {0};
        unsigned sequence[] = {word == 1 ? 1 : 3, word == 1 ? 2 : 4, 3, 4};
        for (unsigned i=0; i<4; ++i) {
            float row[5] = {0};
            row[sequence[i]] = 1.7f; /* softmax ~0.58 */
            assert(r5_accept(&legacy, row) == (i == 3 ? word : 0));
            assert(!r5_scored(&split, row, limits, NULL));
        }
        assert(split.reason == R5_TIMING && split.proposed == word);
        assert(split.minimum > .57f && split.minimum < .59f);
    }
    r5_decoder weak = {0};
    for (unsigned i=0; i<10; ++i) {
        float row[5] = {0};
        if (!(i%3)) row[i/3+1] = 1.7f;
        assert(!r5_scored(&weak, row, limits, NULL));
    }
    assert(weak.proposed == 1 && weak.reason == R5_LOW);
    partial = 1;
    for (unsigned i=0; i<8+CASCADE_DELAY; ++i) {
        assert(!shared_kws_feed(x, sizeof x, nanos(CLOCK_MONOTONIC), !i, &r));
        assert(r.word == (i == 7+CASCADE_DELAY));
    }
    assert(fabsf(r.confidence-.7310586f) < .00001f);
    assert(verified == 1);
    limits[2] = .75f;
    partial = 1;
    for (unsigned i=0; i<8+CASCADE_DELAY; ++i) {
        assert(!shared_kws_feed(x, sizeof x, nanos(CLOCK_MONOTONIC), !i, &r));
        assert(!r.word);
    }
    assert(verified == 2);
    limits[2] = .60f;
    /* A non-finite verifier output must reject the entire block. */
    verify_out[0] = NAN;
    partial = 1;
    for (unsigned i=0; i<8+CASCADE_DELAY; ++i) {
        int rc = shared_kws_feed(x, sizeof x, nanos(CLOCK_MONOTONIC), !i, &r);
        assert((rc != 0) == (i == 7+CASCADE_DELAY));
        assert(!r.word);
    }
    assert(verified == 3);
    /* Distinguish unavailable confidence from a measured low score. */
    unsigned char rejected[80] = {0};
    float values[80] = {0};
    log_rejection(2, rejected, values, 80);
    rejected[0] = 1;
    log_rejection(3, rejected, values, 80);
    assert(checks == 3 && matches == 1);
#endif
    shared_kws_close();
    assert(destroys == 1 && !devices && shared_kws_open() == 1);
    assert(!__wrap_MI_IPU_DestroyDevice());
    assert(destroys == 2 && devices == 1 && shared_kws_open() == -1);
    assert(shared_kws_feed(x, sizeof x, nanos(CLOCK_MONOTONIC), 0, &r));
    shared_kws_close();
    assert(destroys == 2);
    assert(!__wrap_MI_IPU_CreateCHN(&vision, NULL, NULL, NULL));
    atomic_store(&hold_open, 1);
    assert(shared_kws_poll_open() == -2);
    while (!atomic_load(&entered)) sched_yield();
    for (unsigned i=0; i<40; ++i) assert(shared_kws_poll_open() == -2);
    atomic_store(&hold_open, 0);
    int rc;
    do { sched_yield(); rc=shared_kws_poll_open(); } while (rc == -2);
    assert(rc == 1 && !loading);
    shared_kws_close();
    assert(shared_kws_poll_open() == -2);
    shared_kws_close();
    assert(!loading && !active && destroys == 4);
    assert(shared_kws_poll_open() == -2);
    while (!atomic_load(&done_loading)) sched_yield();
    assert(!__wrap_MI_IPU_DestroyDevice());
    assert(shared_kws_poll_open() == -1 && !active && destroys == 5);
}
#endif
