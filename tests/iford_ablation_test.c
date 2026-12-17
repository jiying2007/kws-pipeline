#include <assert.h>
#include "../integration/iford/cascade_host.c"

static unsigned calls;
static int confirm(const int16_t *pcm, size_t n, unsigned mask, unsigned char *events,
                   float *values, unsigned *prefix) {
    assert(pcm && mask==3 && !*prefix);
    unsigned frames = 1+(n-720)/480;
    events[frames-1]=2;
    values[frames-1]=.9f;
    ++calls;
    return (int)frames;
}

int main(void) {
#ifdef IFORD_ACOUSTIC_TRIAL
    {
        cascade s={0};
        const float silence[5]={10,0,0,0,0};
        int16_t pcm[CASCADE_BLOCK]={0};
        const unsigned char tokens[2]={0};
        for (unsigned i=0;i<96;++i) acoustic_step(&s,silence,0);
        assert(!s.extra && s.used==48 && s.pos==0);
        acoustic_step(&s,silence,2);
        assert(!cascade_push(&s,pcm,tokens,2) && s.mask==2);
        assert(s.countdown==CASCADE_DELAY && !s.extra);
        for (unsigned i=1;i<CASCADE_DELAY;++i) {
            acoustic_step(&s,silence,2);
            assert(!cascade_push(&s,pcm,tokens,2));
        }
        assert(cascade_push(&s,pcm,tokens,2)==2);
        cascade_reset(&s);
        assert(!s.extra && !s.used && !s.next_extra);
        s.next[2]=25;
        acoustic_step(&s,silence,2);
        assert(!cascade_push(&s,pcm,tokens,2) && !s.mask);
    }
#endif
    /* The same-word latch spans 25 PCM blocks across both paths.
       A rejected repeat cannot extend it or silence the other slot. */
    {
        cascade s={0};
        const unsigned char repeat[]={2};
        assert(cascade_direct(&s,2)==2);
        s.blocks=24;
        assert(!cascade_scored(&s,2,repeat,1,NULL,NULL,NULL));
        assert(cascade_direct(&s,1)==1);
        s.blocks=25;
        assert(cascade_scored(&s,2,repeat,1,NULL,NULL,NULL)==2);
        s.blocks=49;
        assert(!cascade_direct(&s,2));
        s.blocks=50;
        assert(cascade_direct(&s,2)==2);
    }
#ifdef IFORD_RECALL_TRIAL
    for (unsigned run=5; run<=6; ++run) {
        cascade s={0};
        for (unsigned i=0;i<12;++i) assert(!cascade_token(&s,i<run ? 3 : 0));
        assert(cascade_token(&s,4)==(run==6 ? 2u : 0u));
        assert(s.isolated==(run==6));
        cascade_token(&s,3);
        assert(!s.isolated);
    }
    for (unsigned delay=15;delay<=76;delay+=61) {
        cascade s={0};
        for (unsigned i=0;i<delay;++i)
            cascade_token(&s,i==0 || i==10 ? 3 : i==5 ? 2 : 0);
        assert(cascade_token(&s,4)==(delay==15 ? 3u : 1u));
    }
#endif
#ifdef IFORD_SIX_TRIAL
    {
        unsigned state=0;
        const float wo[6]={0,0,0,0,3,1}, other[6]={0,0,0,0,3,4}, blank[6]={5};
        assert(six_other(&state,other));
        assert(six_other(&state,wo));
        assert(!six_other(&state,blank) && state==0);
        assert(!six_other(&state,wo));
        assert(!six_other(&state,other));
    }
    /* Only a complete, short repeat can cross the relaxed burst gate. */
    for (unsigned mode=0; mode<3; ++mode) {
        const float limits[]={.6f,.53f};
        r5_decoder d={0};
        const unsigned at[]={0,1,4,5};
        for (unsigned k=0;k<4;++k) {
            float logits[5]={0};
            logits[3+k%2]=k==0 ? (mode==0 ? 2.f : 2.3f) : 10.f;
            d.frame=at[k];
            unsigned id=r5_scored_class(&d,logits,limits,NULL,mode==2 && k==1);
#ifdef IFORD_WORD_TRIAL
            assert(id==(k==3 && mode!=2 ? 2u : 0u));
#elif defined(IFORD_BURST_TRIAL)
            assert(id==(k==3 && mode==1 ? 2u : 0u));
#else
            assert(!id);
#endif
        }
    }
#ifdef IFORD_WORD_TRIAL
    {
        r5_decoder d={.confidence={.6124584f,.9800137f,.8733044f,.9999987f},
                      .at={18,19,22,23}};
        assert(fabsf(r5_repeat_score(&d,d.confidence[0])-.817014f)<.00001f);
        d.at[3]=26;
        assert(r5_repeat_score(&d,d.confidence[0])==d.confidence[0]);
        assert(!r5_repeat_score(&d,0));
        const float limits[]={.6f,.8f};
        memset(&d,0,sizeof d);
        for (unsigned i=0;i<4;++i) {
            float logits[5]={0};
            logits[3+i%2]=i ? 10.f : 2.f;
            d.frame=(i/2)*4+i%2;
            assert(!r5_scored_class(&d,logits,limits,NULL,0));
        }
        assert(!d.next[2]);
    }
#endif
#endif
#ifdef IFORD_COMPETITION_TRIAL
    /* A rejected syllable cannot move the onset or start a cooldown. */
    for (unsigned reject=0; reject<2; ++reject) {
        r5_decoder d = {0};
        const float limits[] = {.6f, .53f};
        for (unsigned i=0;i<4;++i) {
            float logits[5]={0};
            logits[3+(i%2)]=10;
            d.frame=i*10;
            unsigned id=r5_scored_class(&d,logits,limits,NULL,reject && i==1);
            assert(id==(!reject && i==3 ? 2u : 0u));
            assert(!r5_scored_class(&d,logits,limits,NULL,0));
        }
        assert(d.at[1]==10 && !!d.next[2]==!reject);
    }
    float silence[32]={0}, wo[5]={0,0,0,0,1}, blank[5]={1};
    competition_state state={0};
    for (unsigned j=0;j<COMP_FRAMES+1;++j)
        assert(!competition_step(&state,silence,wo));
    /* Exercise true inference after a ring wrap using a learned direction. */
    unsigned accepted=0;
    for (unsigned k=0;k<12 && !accepted;++k) {
        memset(&state,0,sizeof state);
        competition_step(&state,silence,blank);
        for (unsigned t=0;t<COMP_FRAMES;++t) {
            float x[COMP_DIM];
            for (unsigned j=0;j<COMP_DIM;++j)
                x[j]=10.f*competition_centers[k*COMP_N+t*COMP_DIM+j];
            accepted=competition_step(&state,x,t+1==COMP_FRAMES ? wo : blank);
        }
    }
    assert(accepted && wo[4]==1.f && wo[0]==0.f);
    assert(competition_step(&state,silence,wo));
    assert(!competition_step(&state,silence,blank));
    assert(!state.active && !state.other);
#endif
#if defined(IFORD_K2_RISK_TRIAL) && defined(IFORD_K2_ONSET_TRIAL)
    for (unsigned mode=0; mode<5; ++mode) {
        unsigned seq[] = {3, mode==1 ? 0 : 1, 3, 4, 3, 4};
        unsigned at[] = {0,1,2,mode==2 ? 15 : 16,24,mode==3 ? 31 : 32};
        r5_decoder d = {0};
        float thresholds[] = {.6f,.53f};
        for (unsigned i=0; i<6; ++i) {
            float row[5] = {0};
            row[seq[i]] = 10;
            d.frame = at[i];
            unsigned id = r5_scored(&d,row,mode==4 ? NULL : thresholds,NULL);
            assert(id==(i==5 && mode ? 2u : 0u));
        }
        assert(d.reason==(mode ? R5_NONE : R5_TIMING));
        assert(!!d.next[2]==!!mode);
    }
#endif
#ifdef IFORD_K2_RISK_TRIAL
    /* Fast isolated burst, split onset, competing onset, clean slow speech. */
    const unsigned seq[][6] = {{0,0,3,4,3,4},{3,0,3,4,3,4},{3,1,3,4,3,4},{0,0,3,4,3,4}};
    const unsigned times[][6] = {{0,1,12,15,16,20},{0,1,12,15,16,20},
                                  {0,1,2,11,27,38},{0,1,2,11,27,38}};
    for (unsigned k=0; k<4; k++) {
        r5_decoder d = {0};
        float thresholds[] = {.6f,.53f};
        for (unsigned i=0; i<6; ++i) {
            float row[5] = {0};
            row[seq[k][i]] = 10;
            d.frame = times[k][i];
            assert(r5_scored(&d,row,thresholds,NULL)==(i==5 && k%2 ? 2u : 0u));
        }
        assert(d.reason==(k%2 ? R5_NONE : R5_TIMING));
        assert(!!d.next[2]==(k%2));
    }
#endif
    enum { blocks = 31, frames = 2*blocks-1 };
    static int16_t pcm[blocks*640];
    static float logits[frames][5];
    unsigned char hits[blocks], checks[blocks];
    float confidence[blocks], limits[] = CASCADE_DEFAULTS;
    for (unsigned i=0; i<4; ++i) logits[5*i][i+1]=10;
    for (int mode=DIRECT_ONLY; mode<=PERIODIC_ONLY; ++mode) {
        calls=0;
        assert(!cascade_replay_tail(pcm, blocks*640, logits[0], frames, confirm, hits,
                                    checks, mode, limits, confidence));
        assert(calls==(mode==DIRECT_ONLY ? 0u : 3u));
        for (unsigned b=0; b<blocks; ++b) {
            assert(hits[b]==(mode==DIRECT_ONLY ? (b==8) : 2*(b==14)));
            assert(checks[b]==(mode==PERIODIC_ONLY && (b==14 || b==29 || b==30) ? 3 : 0));
        }
    }
}
