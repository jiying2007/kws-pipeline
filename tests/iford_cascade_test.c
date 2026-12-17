#include "../integration/iford/cascade.h"
#include <assert.h>

static void prefix_test(void) {
    static cascade s;
#ifdef IFORD_ORDER_TRIAL
    const unsigned seq[][5] = {{3,4,1,3,4},{1,2,1,3,4},{3,4,1,3,4},
                               {3,4,1,3,4},{1,2,3,2,4},{3,4,1,3,4}};
    const unsigned ends[] = {36,36,29,80,36,36};
    const unsigned routes[] = {2,1,0,0,0,0};
    for (unsigned row=0; row<6; ++row) {
        cascade_reset(&s);
        const unsigned times[] = {0,10,18,22,ends[row]};
        unsigned proposal=0;
        for (unsigned j=0; j<5; ++j) {
            s.frame = times[j];
            if (row==5 && j==4) s.mask=1;
            proposal = cascade_token(&s,seq[row][j]);
        }
        assert(proposal==routes[row]);
        assert(!s.next[1] && !s.next[2]);
    }
    cascade_reset(&s);
#endif
#ifdef IFORD_ROUTE_TRIAL
    const float limits[] = {.60f,.53f,.60f,.50f};
    unsigned char ids[21] = {2};
    float values[21] = {1};
    assert(!cascade_scored(&s,1,ids,21,values,limits,NULL));
    values[20] = .949f;
    ids[20] = 2;
    assert(!cascade_scored(&s,1,ids,21,values,limits,NULL));
    values[20] = .95f;
    assert(cascade_scored(&s,1,ids,21,values,limits,NULL)==2);
    assert(!cascade_scored(&s,1,ids,21,values,limits,NULL));
    cascade_reset(&s);
    ids[19] = 1;
    values[19] = .61f;
    assert(cascade_scored(&s,1,ids,21,values,limits,NULL)==1);
    cascade_reset(&s);
#endif
#ifdef IFORD_K2_REPEAT_TRIAL
    const unsigned char xiao = 3, wo = CASCADE_WEAK_WO;
    const float low_wo[] = {-2,-2,-2,0,1.9f}, high_wo[] = {-2,-2,-2,0,2.f};
    assert(cascade_evidence(low_wo,4)==wo && cascade_evidence(high_wo,4)==4);
    int16_t silence[CASCADE_BLOCK] = {0};
    for (unsigned span=9; span<=21; ++span) {
        cascade_reset(&s);
        assert(!cascade_push(&s,silence,&xiao,1));
        s.frame = span;
        assert(!cascade_push(&s,silence,&wo,1));
        assert(s.isolated == (span>=10 && span<=20));
        if (!s.isolated) continue;
        assert(s.countdown==CASCADE_DELAY && s.mask==2);
        assert(!cascade_push(&s,silence,&xiao,1));
        assert(!s.isolated && !s.mask && !s.countdown);
        assert(!cascade_push(&s,silence,&wo,1));
        assert(s.countdown==CASCADE_DELAY && s.mask==2);
    }
    cascade_reset(&s);
#endif
    const float weak[] = {4, 3, 1, 0, 0};
    const float distant[] = {4, 2, 1, 0, 0};
    assert(cascade_evidence(weak, 0) == CASCADE_WEAK_PREFIX);
    assert(cascade_evidence(distant, 0) == 0);
    assert(cascade_evidence(weak, 3) == 3);
    for (unsigned age=3; age<=46; ++age) {
        cascade_reset(&s);
        assert(!cascade_token(&s, CASCADE_WEAK_PREFIX));
        assert(!s.previous && !s.tokens);
        for (unsigned i=1; i<age; ++i) assert(!cascade_token(&s, 0));
        assert(!cascade_token(&s, 3));
        for (int i=0; i<3; ++i) assert(!cascade_token(&s, 0));
        assert(cascade_token(&s, 4) == (age>=4 && age<=45));
    }
    cascade_reset(&s);
    assert(!cascade_token(&s, 4));
    assert(!cascade_token(&s, CASCADE_WEAK_PREFIX));
    for (int i=0; i<50; ++i) assert(!cascade_token(&s, 0));
    assert(!cascade_token(&s, 3));
    for (int i=0; i<5; ++i) assert(!cascade_token(&s, 0));
    assert(cascade_token(&s, 4)==2);
    for (unsigned gap=7; gap<=8; ++gap) {
        cascade_reset(&s);
        assert(!cascade_token(&s, 4));
        for (unsigned i=1; i<gap; ++i) assert(!cascade_token(&s, 0));
        assert(!cascade_token(&s, 2));
        for (unsigned i=1; i<gap; ++i) assert(!cascade_token(&s, 0));
        assert(cascade_token(&s, 4)==(gap==8));
        cascade_reset(&s);
        assert(!cascade_token(&s, 1));
        assert(!cascade_token(&s, 2));
        for (unsigned i=2; i<gap; ++i) assert(!cascade_token(&s, 0));
        assert(!cascade_token(&s, 2));
        assert(cascade_token(&s, 4)==(gap==8));
    }
    cascade_reset(&s);
    assert(!cascade_token(&s, 2));
    assert(!cascade_token(&s, 1));
    assert(!cascade_token(&s, 3));
    assert(cascade_token(&s, 4)==1);
}

int main(void) {
    prefix_test();
    static cascade s;
    static int16_t pcm[640], window[CASCADE_WINDOW];
    const unsigned char tokens[][2] = {{1,2}, {3,4}};
    unsigned char events[80] = {0};
    cascade_reset(&s);
    cascade_retry(&s, 1, 1);
    assert(!s.mask); /* startup silence */
    assert(!cascade_push(&s, pcm, NULL, 0));
    cascade_retry(&s, 2, 1);
    assert(!s.mask);
    cascade_retry(&s, 3, 1);
    assert(s.mask == 1 && s.retry);
    for (unsigned i=0; i<7; ++i) assert(!cascade_push(&s, pcm, NULL, 0));
    assert(cascade_push(&s, pcm, NULL, 0) == 1);
    cascade_retry(&s, 1, 1);
    assert(!s.mask && !s.countdown);
    assert(!cascade_push(&s, pcm, tokens[0], 2));
    assert(!cascade_push(&s, pcm, tokens[1], 2));
    assert(!s.retry && s.mask == 1);
    assert(cascade_direct(&s, 1) == 1);
    assert(!s.countdown && !s.mask);
    cascade_reset(&s);
    assert(!cascade_push(&s, pcm, NULL, 0));
    cascade_retry(&s, 3, 2);
    assert(cascade_direct(&s, 2) == 2);
    assert(!s.countdown && !s.mask && !s.retry);
    for (unsigned gap=4; gap<=5; ++gap) {
        cascade_reset(&s);
        assert(!cascade_token(&s, 4));
        for (unsigned i=1; i<gap; ++i) assert(!cascade_token(&s, 0));
        assert(!cascade_token(&s, 2));
        assert(!cascade_token(&s, 0));
        assert(!cascade_token(&s, 3));
        assert(cascade_token(&s, 4) == (gap == 4 ? 3u : 1u));
    }
    const unsigned char paths[][5] = {{4,0,4,3,4}, {4,3,0,3,4},
                                      {2,0,4,3,4}, {3,0,4,3,4}};
    for (unsigned p=0; p<4; ++p) {
        for (unsigned span=75; span<=76; ++span) {
            cascade_reset(&s);
            assert(!cascade_token(&s, paths[p][0]));
            for (unsigned i=4; i<span; ++i) assert(!cascade_token(&s, 0));
            for (unsigned i=1; i<4; ++i) assert(!cascade_token(&s, paths[p][i]));
            assert(cascade_token(&s, 4) == (p<2 && span==75 ? 3u : 2u));
        }
    }
    cascade_reset(&s);
    /* Blank-separated repeated third onset leaves both words eligible. */
    const unsigned char repeated[] = {2,3,0,3,4};
    for (unsigned i=0; i<sizeof repeated; ++i)
        assert(!cascade_push(&s, pcm, repeated+i, 1));
    assert(s.proposed == 3 && s.mask == 3);
    for (int i=1; i<CASCADE_DELAY; ++i) assert(!cascade_push(&s, pcm, NULL, 0));
    assert(cascade_push(&s, pcm, NULL, 0) == 3);
    events[79] = 1;
    assert(cascade_confirm(&s,3,events,80) == 1);
    for (unsigned i=0; i<sizeof repeated; ++i)
        assert(!cascade_push(&s, pcm, repeated+i, 1));
    assert(s.proposed == 2 && s.mask == 2);
    events[79] = 0;
    for (unsigned gap=7; gap<=8; ++gap) {
        cascade_reset(&s);
        assert(!cascade_token(&s, 1));
        assert(!cascade_token(&s, 2));
        for (unsigned i=1; i<gap; ++i) assert(!cascade_token(&s, 0));
        assert(cascade_token(&s, 4) == (gap == 8));
        cascade_reset(&s);
        assert(!cascade_token(&s, 1));
        for (unsigned i=1; i<gap; ++i) assert(!cascade_token(&s, 0));
        assert(!cascade_token(&s, 3));
        assert(cascade_token(&s, 4) == (gap == 8));
    }
    cascade_reset(&s);
    assert(!cascade_token(&s, 2));
    assert(!cascade_token(&s, 3));
    assert(!cascade_token(&s, 4));
    cascade_reset(&s);
    for (int b=0; b<100; b++) {
        for (int i=0; i<640; i++) pcm[i] = (int16_t)(640*b+i);
        assert(!cascade_push(&s, pcm, NULL, 0));
    }
    assert(cascade_copy(&s, window) == CASCADE_WINDOW);
    for (int i=0; i<CASCADE_WINDOW; i++)
        assert(window[i] == (int16_t)(64000-CASCADE_WINDOW+i));
    assert(!cascade_push(&s, pcm, tokens[0], 2));
    assert(!cascade_push(&s, pcm, tokens[1], 2));
    for (int i=1; i<CASCADE_DELAY; ++i) assert(!cascade_push(&s, pcm, NULL, 0));
    assert(cascade_push(&s, pcm, NULL, 0) == 1);
    events[0] = 1;
    events[79] = 2;
    assert(!cascade_confirm(&s, 1, events, 80));
    assert(cascade_confirm(&s, 2, events, 80) == 2);
    assert(!cascade_confirm(&s, 2, events, 80));
    cascade_reset(&s);
    assert(!s.mask && !s.filled && !s.blocks);
    assert(!cascade_push(&s, pcm, tokens[1], 2));
    assert(!cascade_push(&s, pcm, tokens[1], 2));
    assert(s.mask == 2);
    assert(cascade_direct(&s, 2) == 2);
    assert(!s.mask && !s.countdown);
    assert(!cascade_direct(&s, 2));
    assert(!cascade_confirm(&s, 2, events, 80));
    cascade_reset(&s);
    for (int i=0; i<=CASCADE_DELAY; ++i) assert(!cascade_push(&s, pcm, NULL, 0));
    assert(cascade_copy(&s, window) == (CASCADE_DELAY+1)*640);
    return 0;
}
