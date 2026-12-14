#include "r1_repair.h"
#include <stdio.h>
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "failed line %d\n", __LINE__); return 1; } } while (0)
enum { NI = 1027, HAO = 1401, XIAO = 1462, WO = 2093, OTHER = 1600 };
static double scores[2601];
static fsmn_detector d;
static r1_history h;
static int packed;

static int step(unsigned best, unsigned alt, double margin) {
    scores[best] = 10;
    if (alt) scores[alt] = 10 - margin;
    unsigned other = 1;
    for (unsigned i = 2; i < 2601; ++i) {
        if (i == NI || i == HAO || i == XIAO || i == WO) continue;
        if (scores[i] > scores[other]) other = i;
    }
    double y[R1_PACKED_COUNT] = {scores[0], scores[NI], scores[HAO], scores[XIAO], scores[WO],
                                 scores[other], other};
#if R1_WU_PAIR
    y[R1_WU_SCORE] = r1_wu_score(scores);
#endif
    if (r1_packed_best(y) != best) return -1;
    int rc = r1_repair_step(&h, &d, d.next_frame, best, packed ? y : scores, packed);
    scores[best] = scores[alt] = 0;
    return rc;
}
static int push(unsigned best) { return step(best, 0, 0); }

#if R1_PENDING
#include "r1_pending.h"
static int deny_partial(const struct r1d_stream *core) { (void)core; return 1; }

static int pending_phase_cases(void) {
    static const struct {
        unsigned hao, xiao, wo, next_xiao, next_wo, word, delivery;
    } rows[] = {
        /* Six frames after HAO, with and without enough prefix span. */
        {12,18,22,31,36, R1_PENDING_PHASE && !R1_PENDING_STRICT ? 2 : 1,
                         R1_PENDING_PHASE && !R1_PENDING_STRICT ? 36 : 22},
        {12,19,23,32,37, 2,37},
        {11,17,21,30,35, 1,21},
        /* A one-frame first pair bypasses the wait. */
        {12,19,20,0,0, 1,R1_PENDING_PHASE ? 20 : 29},
        /* The compact pair gets exactly one extra frame at both deadlines. */
        {11,18,21,31,36, R1_PENDING_PHASE ? 2 : 1, R1_PENDING_PHASE ? 36 : 30},
        {11,18,21,32,36, 1,R1_PENDING_PHASE ? 31 : 30},
        {11,18,21,30,37, 1,R1_PENDING_PHASE ? 36 : 35},
    };
    for (unsigned i=0; i<sizeof(rows)/sizeof(rows[0]); ++i) {
        r1_history_reset(&h,&d);
        r1_pending p = {0};
        for (unsigned f=0; f<=rows[i].delivery; ++f) {
            unsigned t = !f ? NI : f==rows[i].hao ? HAO :
                (f==rows[i].xiao || f==rows[i].next_xiao) ? XIAO :
                (f==rows[i].wo || f==rows[i].next_wo) ? WO : 0;
            scores[t]=10;
            double y[R1_PACKED_COUNT]={scores[0],scores[NI],scores[HAO],scores[XIAO],
                                       scores[WO],0,OTHER};
#if R1_WU_PAIR
            y[R1_WU_SCORE]=r1_wu_score(scores);
#endif
            fsmn_event e={FSMN_SDK_ABI,0,3,f,0,720+480*f,800+480*f};
            int rc=r1_pending_step(&p,&h,&d,f,t,packed?y:scores,packed,NULL,NULL,&e);
            scores[t]=0;
            CHECK(rc==(f==rows[i].delivery ? (int)rows[i].word : 0));
            if (rc) {
                CHECK(e.model_frame==(rc==1 ? rows[i].wo : rows[i].next_wo));
                CHECK(e.delivery_end_sample==800+480*f && !p.held.keyword_id);
            }
        }
    }
    return 0;
}

static int pending_cases(void) {
    for (int mode=0; mode<13; ++mode) {
        r1_history_reset(&h, &d);
        r1_pending p = {0};
        fsmn_event e;
        d.next_allowed[0] = 2;
        if (mode==3) d.next_allowed[1] = 80;
        /* Exercise both sides of the inclusive last K2 frame, with and
         * without compact-pair slack. Keep the expected deadline independent. */
        unsigned compact = mode >= 11;
        unsigned deadline = 36u + (unsigned)(compact && R1_PENDING_PHASE);
        if (mode>=9) d.next_allowed[1] = deadline + (unsigned)(mode==10 || mode==12);
        uint64_t old_k2 = d.next_allowed[1];
        int early = R1_PENDING_COOLDOWN && (mode==3 || mode==10 || mode==12);
        int switched = mode==0 || mode==8 || mode==9 || mode==11;
        unsigned last = mode==1 ? 31 : mode==2 ? 25 : mode==5 || early ? 22 : mode==6 ? 24 : deadline;
        for (unsigned f=0; f<=last; ++f) {
            unsigned token = f==0 ? NI : f==11 ? HAO : f==18+compact ? XIAO : f==22 ? WO : 0;
            if (mode==2 && f==25) token=NI;
            if (mode==6 && f>22) token=WO;
            if (mode==8 && f==27) token=XIAO;
            if (f==31 && mode!=1 && mode!=8) token=XIAO;
            if (f==deadline && mode!=7) token=WO;
            double y[R1_PACKED_COUNT]={0};
            scores[token]=10;
            y[token==NI?1:token==HAO?2:token==XIAO?3:token==WO?4:0]=10;
            y[R1_OTHER_ID]=OTHER;
#if R1_WU_PAIR
            y[R1_WU_SCORE]=r1_wu_score(scores);
#endif
            e=(fsmn_event){FSMN_SDK_ABI,0,3,f,0,720+480*f,800+480*f};
            int rc=r1_pending_step(&p,&h,&d,f,token,packed?y:scores,packed,
                                   mode==4?deny_partial:NULL,NULL,&e);
            scores[token]=0;
            if (f==22) CHECK(p.held.keyword_id==(early ? 0u : 1u) && !h.used && !d.used);
            if (f<last || mode==5 || mode==6) CHECK(!rc);
            else CHECK(rc==(switched?2:1));
        }
        if (mode==5 || mode==6) {
            CHECK(r1_pending_flush(&p,13000,&e)==1);
            CHECK(!r1_pending_flush(&p,13000,&e));
            CHECK(e.delivery_end_sample==13000);
        } else CHECK(e.delivery_end_sample==800+480*last);
        CHECK(!p.held.keyword_id && e.segment==3);
        if (switched) {
            CHECK(e.first_token_frame==18+compact && e.model_frame==deadline);
            CHECK(d.next_allowed[0]==2 && d.next_allowed[1]==deadline+FSMN_REFRACTORY_FRAMES);
            CHECK(!h.used && !d.used);
        } else {
            CHECK(e.first_token_frame==0 && e.model_frame==22 && e.dependency_end_sample==11280);
            CHECK(d.next_allowed[0]==22+FSMN_REFRACTORY_FRAMES);
            CHECK(d.next_allowed[1]==old_k2);
        }
    }
    return 0;
}
#endif

static int exercise(void) {
#if R1_K2_LEADING_WO
    for (unsigned mode = 0; mode < 10; ++mode) {
        r1_history_reset(&h, &d);
        d.next_allowed[1] = 2;
        CHECK(!push(mode == 2 ? 1932 : mode == 1 || mode == 3 ? WO : OTHER));
        for (unsigned i=1; i<(mode == 4 ? 9 : 8); ++i) CHECK(!push(0));
        if (mode == 5) r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        for (unsigned i=1; i<(mode == 6 ? 10 : mode == 3 || mode == 7 ? 5 : 11); ++i)
            CHECK(!push(0));
        CHECK(!push(WO));
        for (unsigned i=1; i<(mode == 3 ? 21 : mode == 7 ? 20 : 7); ++i) CHECK(!push(0));
        CHECK(!push(XIAO));
        for (unsigned i=1; i<(mode == 8 ? 9 : 8); ++i) CHECK(!push(0));
        if (mode == 9) r1_history_reset(&h, &d);
        int veto = mode == 0 || mode == 1;
#if !R1_K2_LEADING_FIRST_ONLY
        veto |= mode == 3;
#endif
        CHECK(push(WO) == (veto || mode == 9 ? 0 : 2));
        if (veto) {
            CHECK(!d.used && !h.used && d.next_allowed[1] == 2);
            CHECK(!push(XIAO) && !push(WO) && !push(XIAO) && push(WO) == 2);
        }
    }
#endif
#if R1_K2_ISOLATED
    for (unsigned mode = 0; mode < 11; ++mode) {
        r1_history_reset(&h, &d);
        d.next_allowed[1] = 2;
        CHECK(!push(XIAO));
        unsigned first = mode == 1 ? 3 : mode == 2 ? 5 : 4;
        for (unsigned i = 1; i < first-1; ++i) CHECK(!push(0));
        scores[OTHER] = mode == 3 ? 5 : 7;
        CHECK(!step(0, WO, mode == 4 ? 4 : 5));
        scores[OTHER] = 0;
        scores[0] = mode == 5 ? 4.99 : 5;
        CHECK(!step(WO, OTHER, mode == 6 ? 4.01 : 4));
        scores[0] = 0;
        scores[OTHER] = 7;
        if (mode == 7) CHECK(!push(WO));
        else CHECK(!step(0, WO, mode == 8 ? 4 : 5));
        scores[OTHER] = 0;
        for (unsigned i = 2; i < (mode == 9 ? 6 : 5); ++i) CHECK(!push(0));
        CHECK(!push(XIAO));
        for (unsigned i = 1; i < (mode == 10 ? 6 : 5); ++i) CHECK(!push(0));
        CHECK(push(WO) == (mode < 2 ? 0 : 2));
        CHECK(!h.used && !d.used);
        if (mode < 2) CHECK(d.next_allowed[1] == 2);
    }
#endif
#if R1_K2_EARLY_WO
    for (unsigned mode = 0; mode < 14; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        for (unsigned i = 1; i < 4; ++i) CHECK(!push(0));
        scores[OTHER] = mode == 3 ? 8.51 : 8.5;
        CHECK(!step(0, WO, mode == 2 ? 3.01 : 3));
        scores[OTHER] = 0;
        if (mode == 4) r1_history_reset(&h, &d);
        if (mode == 5) d.next_allowed[1] = 80;
        unsigned middle = mode == 6 ? 3 : mode == 12 ? 16 : mode == 13 ? 17 :
                          mode >= 10 ? 5 : 4;
        for (unsigned i = 1; i < middle; ++i) CHECK(!push(0));
        CHECK(!push(XIAO));
        unsigned last = mode == 7 ? 7 : mode == 8 ? 4 : mode == 9 ? 6 : 5;
        for (unsigned i = 1; i < last; ++i) CHECK(!push(0));
        scores[0] = mode == 1 ? 4 : mode == 10 ? 6 : mode == 11 ? 5.99 : 3.99;
        int accept = mode == 12 || (R1_K2_EARLY_SPACED ? mode == 11 : mode == 0 || mode == 9);
        CHECK(push(WO) == (accept ? 2 : 0));
        if (mode == 5) CHECK(d.next_allowed[1] == 80);
    }
#endif
#if R1_K2_FIRST_WU
    for (unsigned mode = 0; mode < 8; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        unsigned gap = mode == 7 ? 10 : 5;
        for (unsigned i = 1; i < gap; ++i) CHECK(!push(0));
        unsigned id = mode == 0 ? 1164 : mode == 1 ? 1479 : mode == 3 ? OTHER : 1229;
        scores[id] = mode == 4 ? 7 : 8;
        CHECK(!step(0, WO, 3));
        scores[id] = 0;
        if (mode == 6) CHECK(!step(0, WO, 2));
        else CHECK(!push(0));
        for (unsigned i = 2; i < 6; ++i) CHECK(!push(0));
        CHECK(!push(XIAO));
        for (unsigned i = 1; i < gap; ++i) CHECK(!push(0));
        scores[0] = mode == 5 || mode == 7 ? 5.99 : 6;
        CHECK(push(WO) == (mode >= 3 ? 2 : 0));
        CHECK((d.next_allowed[1] != 0) == (mode >= 3));
    }
#endif
#if R1_K2_LONG_PAIR
    for (unsigned mode = 0; mode < 10; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        unsigned first = mode == 1 ? 6 : mode == 2 ? 10 : 8;
        for (unsigned i = 1; i < first; ++i) CHECK(!push(0));
        CHECK(!step(WO, OTHER, mode == 3 ? 4 : 5));
        for (unsigned i = 1; i < 7; ++i) CHECK(!push(0));
        scores[OTHER] = mode == 4 ? 5.51 : 5.5;
        CHECK(!step(0, XIAO, mode == 5 ? 2.51 : 2.5));
        scores[OTHER] = 0;
        if (mode == 6) r1_history_reset(&h, &d);
        for (unsigned i = 1; i < 7; ++i) {
            if (mode == 7 && i == 1) CHECK(!step(0, XIAO, 3));
            else CHECK(!push(0));
        }
        if (mode == 8) d.next_allowed[1] = 100;
        CHECK(step(WO, OTHER, mode == 9 ? 4 : 5) == (mode == 0 ? 2 : 0));
        if (!mode) CHECK(!h.used && !d.used);
    }
#endif
#if R1_K2_FIRST_BLANK
    for (unsigned mode = 0; mode < 12; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        unsigned first = mode == 1 ? 4 : 5;
        for (unsigned i = 1; i < first; ++i) CHECK(!push(0));
        scores[OTHER] = mode == 2 ? 8.01 : 6;
        scores[NI] = mode == 3 ? 6 : 0;
        CHECK(!step(0, WO, mode == 4 ? 4.01 : 4));
        scores[OTHER] = scores[NI] = 0;
        if (mode == 5) r1_history_reset(&h, &d);
        unsigned middle = mode == 6 ? 3 : 6;
        for (unsigned i = 1; i < middle; ++i) {
            if (i == 4 && mode == 10) CHECK(!step(0, WO, 1));
            else CHECK(!push(0));
        }
        CHECK(!push(XIAO));
        unsigned last = mode == 7 ? 8 : mode == 11 ? 4 : 5;
        for (unsigned i = 1; i < last; ++i) CHECK(!push(0));
        if (mode == 8) d.next_allowed[1] = 100;
        int accept = mode == 0 || mode == 10;
        CHECK(step(WO, OTHER, mode == 9 ? 4 : 4.01) == (accept ? 2 : 0));
        if (accept) CHECK(!h.used && !d.used && d.token_frames[0] == 0);
        else CHECK(d.next_allowed[1] == (mode == 8 ? 100u : 0u));
    }
#endif
#if R1_K2_WU
    for (int mode = 0; mode < 7; ++mode) {
        r1_history_reset(&h, &d);
        scores[0] = mode == 3 ? 8.99 : 9.0;
        CHECK(push(XIAO) == 0);
        for (int i = 1; i < 5; ++i) CHECK(push(0) == 0);
        CHECK(step(WO, mode == 0 ? 1164 : mode == 1 ? 1229 : mode == 5 ? OTHER : 1479,
                   mode == 4 ? 1.01 : 1.0) == 0);
        for (int i = 6; i < 16; ++i) CHECK(push(0) == 0);
        CHECK((mode == 6 ? step(OTHER, XIAO, 0.5) : push(XIAO)) == 0);
        for (int i = 17; i < 21; ++i) CHECK(push(0) == 0);
        int veto = mode < 3 || mode == 6;
        CHECK(push(WO) == (veto ? 0 : 2));
        if (veto) CHECK(!h.used && !d.used && !d.next_allowed[1]);
    }
#endif
#if R1_K1_BRIDGE
    for (unsigned mode=0; mode<10; ++mode) {
        r1_history_reset(&h, &d);
        if (mode==6) d.next_allowed[0]=100;
        CHECK(!push(NI) && !push(HAO) && !push(XIAO));
        if (mode==1) CHECK(!push(0));
        unsigned rival=mode==2 ? 1164 : mode==3 ? OTHER : 2571;
        CHECK(!step(rival, WO, mode==4 ? 2.01 : 2.0));
        if (mode==7) r1_history_reset(&h, &d);
        CHECK(!push(0) && !push(0));
        if (mode==5) CHECK(!push(0));
        int rc = mode==8 ? step(WO, OTHER, 4.0) : mode==9 ? push(OTHER) : push(WO);
        CHECK(rc==(mode==0));
        if (rc) CHECK(!h.used && !d.used && d.token_frames[0]==0);
        else CHECK(d.next_allowed[0]==(mode==6 ? 100u : 0u));
        CHECK(!d.next_allowed[1]);
    }
#endif
#if R1_PENDING
    CHECK(!pending_cases());
    CHECK(!pending_phase_cases());
#endif
#if R1_K1_TAIL_LIMIT && R1_COMPETITOR
    for (unsigned gap = 20; gap <= 21; ++gap) {
        r1_history_reset(&h, &d);
        CHECK(!step(OTHER, NI, 2) && !push(HAO) && !push(XIAO));
        for (unsigned j = 1; j < gap; ++j) CHECK(!push(0));
        CHECK(push(WO) == (gap == 20));
        CHECK(!!d.next_allowed[0] == (gap == 20));
        CHECK(!d.next_allowed[1]);
    }
#endif
#if R1_K1_OVERLAP
    for (unsigned mode = 0; mode < 5; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(NI));
        for (unsigned i = 1; i < (mode == 1 ? 20u : 21u); ++i) CHECK(!push(0));
        CHECK(!push(HAO));
        scores[0] = (mode == 2 || mode == 4 ? 8.99 : 9.0) - (mode >= 3 ? 2.0 : 0.0);
        CHECK(!(mode >= 3 ? step(OTHER, XIAO, 2) : push(XIAO)));
        scores[0] = 0;
        int hit = mode != 0 && mode != 3;
        CHECK(push(WO) == hit);
        CHECK(!d.used && !h.used && !!d.next_allowed[0] == hit);
        CHECK(!d.next_allowed[1]);
    }
#endif
#if R1_K1_ORIGINAL
    r1_history_reset(&h, &d);
    CHECK(!r1_original_suffix(&h, 0));
    CHECK(!push(NI) && !push(HAO));
    CHECK(r1_original_suffix(&h, 1 + R1_K1_LIMIT));
    CHECK(!r1_original_suffix(&h, 2 + R1_K1_LIMIT));
    CHECK(!push(XIAO) && r1_original_suffix(&h, 40));
    CHECK(!r1_original_suffix(&h, 41));
    CHECK(!push(OTHER) && !r1_original_suffix(&h, 4));
    r1_history_reset(&h, &d);
    CHECK(!push(XIAO) && !push(WO) && !push(XIAO));
    CHECK(!r1_original_suffix(&h, 3));
#if R1_K2_TERMINAL
    CHECK(!r1_original_suffix(&h, 4));
    CHECK(r1_original_suffix(&h, 5) == 2);
    CHECK(r1_original_suffix(&h, 12) == 2);
    CHECK(!r1_original_suffix(&h, 13));
    CHECK(!push(OTHER) && !r1_original_suffix(&h, 5));
    r1_history_reset(&h, &d);
    CHECK(!push(XIAO) && !r1_original_suffix(&h, 5));
    CHECK(!push(WO) && !r1_original_suffix(&h, 5));
#endif
    r1_history_reset(&h, &d);
    CHECK(!r1_original_suffix(&h, 0));
#endif
#if R1_K2_MARGIN
    const unsigned terminal_rivals[] = {2330, 1164, 1229, 1479, OTHER};
    for (unsigned mode = 0; mode < 12; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        for (int j = 1; j < 10; ++j) CHECK(!push(0));
        CHECK(!step(WO, OTHER, mode == 5 ? 4 : 5));
        for (int j = 1; j < 12; ++j) CHECK(!push(0));
        CHECK(!step(0, XIAO, mode == 6 ? 3 : mode == 7 ? 1 : 2.5));
        if (mode == 8) r1_history_reset(&h, &d);
        if (mode == 9) d.next_allowed[1] = d.next_frame + 10;
        for (int j = 1; j < (mode == 10 ? 6 : 4); ++j) CHECK(!push(0));
        if (mode == 11) CHECK(!step(2330, WO, 1));
        else CHECK(step(WO, terminal_rivals[mode < 5 ? mode : 0], mode == 7 ? 2 : 3) == (mode ? 0 : 2));
        if (!mode) CHECK(!h.used && !d.used && d.token_frames[0] == 0);
    }
#endif
#if R1_K2_BLANK
    for (unsigned mode = 0; mode < 8; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        for (int j = 1; j < 8; ++j) CHECK(!push(0));
        CHECK(!step(WO, OTHER, mode == 1 ? 4 : 5));
        for (int j = 1; j < 10; ++j) CHECK(!push(0));
        CHECK(!step(0, XIAO, mode == 2 ? 4.01 : 4));
        if (mode == 3) r1_history_reset(&h, &d);
        if (mode == 4) d.next_allowed[1] = d.next_frame + 10;
        for (int j = 1; j < (mode == 5 ? 2 : mode == 7 ? 6 : 5); ++j) CHECK(!push(0));
        CHECK(step(WO, OTHER, mode == 6 ? 4 : 5) == (mode ? 0 : 2));
        if (!mode) CHECK(!h.used && !d.used && d.token_frames[0] == 0);
    }
#endif
#if R1_K2_XIAO
    for (unsigned mode=0; mode<12; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        for (unsigned i=1; i<5; ++i) CHECK(!push(0));
        scores[0] = mode==1 ? 6.01 : 6;
        CHECK(!step(XIAO, WO, mode==2 ? 2.01 : 2));
        scores[0] = 0;
        if (mode==3) r1_history_reset(&h, &d);
        if (mode==4) d.next_allowed[1]=100;
        unsigned middle = mode==5 ? 17 : mode==6 ? 6 : 16;
        for (unsigned i=1; i<middle; ++i) CHECK(!push(0));
        CHECK(!push(XIAO));
        for (unsigned i=1; i<(mode==7 ? 8u : 6u); ++i) CHECK(!push(0));
        unsigned rival = mode==8 ? 1164 : mode==9 ? OTHER : 2330;
        int rc = mode==10 ? step(2330, WO, 1) : step(WO, rival, mode==11 ? 2 : 3);
        CHECK(rc==(mode ? 0 : 2));
        CHECK(!d.next_allowed[0]);
        if (rc) CHECK(!d.used && !h.used && d.token_frames[0]==0 && d.next_allowed[1]);
        else CHECK(d.next_allowed[1]==(mode==4 ? 100u : 0u));
    }
#endif
#if R1_K2_INNER
    for (unsigned mode = 0; mode <= 15; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        unsigned first = mode == 1 ? 3 : mode == 2 ? 11 : 8;
        for (unsigned j = 1; j < first; ++j) CHECK(!push(0));
        scores[0] = mode == 3 ? 6.001 : 6;
        const unsigned rivals[] = {1164, 1229, 1479};
        unsigned best = mode == 4 ? HAO : mode == 5 ? XIAO : OTHER;
        if (mode >= 12 && mode <= 14) best = rivals[mode-12];
        CHECK(!step(best, WO, mode == 6 ? 2.001 : 2));
        if (mode == 7) r1_history_reset(&h, &d);
        unsigned middle = mode == 8 ? 13 : mode == 15 ? 12 : 8;
        for (unsigned j = 1; j < middle; ++j) CHECK(!push(0));
        CHECK(!push(XIAO));
        unsigned last = mode == 9 ? 5 : mode == 10 ? 10 : 8;
        for (unsigned j = 1; j < last; ++j) CHECK(!push(0));
        int accept = mode == 0 || mode == 10 || mode == 15;
        CHECK(step(WO, OTHER, mode == 11 ? 4 : 4.001) == (accept ? 2 : 0));
        CHECK((d.next_allowed[1] != 0) == accept);
        if (accept) {
            CHECK(!h.used && !d.used && d.token_frames[0] == 0);
            CHECK(!push(XIAO) && !push(WO) && !push(XIAO) && !push(WO));
        }
    }
#endif
#if R1_COMPETITOR && R1_K1_GAP
    for (unsigned gap = 12; gap <= 21; ++gap) {
        r1_history_reset(&h, &d);
        CHECK(!step(OTHER, NI, 1) && !push(HAO));
        for (unsigned j = 1; j < gap; ++j) CHECK(!push(0));
        CHECK(!push(XIAO));
        int accept = gap <= R1_K1_LIMIT;
        CHECK(push(WO) == accept);
        CHECK((d.next_allowed[0] != 0) == accept);
        CHECK(!push(XIAO) && push(WO) == (accept ? 0 : 2));
    }
#endif
#if R1_K2_WEAK_X
    for (unsigned mode = 0; mode <= 15; ++mode) {
        r1_history_reset(&h, &d);
        if (mode == 1 || mode == 2 || mode == 3) {
            scores[0] = mode == 3 ? 5.01 : 5;
            CHECK(!step(WO, XIAO, mode == 2 ? 1.01 : 1));
            scores[0] = 0;
        } else CHECK(!push(XIAO));
        for (unsigned j = 1; j < (mode == 4 ? 2 : mode == 5 ? 7 : 3); ++j) CHECK(!push(0));
        CHECK(!step(WO, OTHER, mode == 6 ? 4 : 5));
        CHECK(!push(0));
        if (mode == 7) CHECK(!push(0));
        scores[0] = mode == 8 ? 7.99 : mode == 9 ? 9.51 : 9.5;
        CHECK(!step(mode == 10 ? 1229 : 1932, XIAO, mode == 11 ? 1.01 : 1));
        scores[0] = 0;
        CHECK(!push(0));
        if (mode == 12) CHECK(!push(0));
        CHECK(!push(XIAO));
        for (unsigned j = 1; j < (mode == 13 ? 2 : mode == 14 ? 7 : 6); ++j) CHECK(!push(0));
        CHECK(step(WO, OTHER, mode == 15 ? 4 : 5) == (mode < 2 ? 2 : 0));
        CHECK((d.next_allowed[1] != 0) == (mode < 2));
        if (mode < 2) CHECK(!h.used && !d.used && !d.token_frames[0]);
    }
#endif
    for (unsigned variant = 0; variant <= 11; ++variant) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        for (unsigned n = 1; n < 6 + (variant == 1); ++n) CHECK(!push(0));
        CHECK(!push(WO) && !push(0));
        if (variant == 2) CHECK(!push(0));
        if (variant == 3) scores[0] = 8.001;
        if (variant >= 9) {
            scores[0] = 8;
            scores[XIAO] = variant == 9 ? 8 : 9;
        }
        CHECK(!step(variant == 4 ? NI : 1932, WO, variant == 5 || variant == 11 ? 2.001 : 2.0));
        scores[XIAO] = 0;
        for (unsigned n = 1; n < 5 + (variant == 6); ++n) CHECK(!push(0));
        CHECK(!push(XIAO));
        for (unsigned n = 1; n < 6 + (variant == 7); ++n) CHECK(!push(0));
        if (variant == 8) r1_history_reset(&h, &d);
        int accept = R1_K2_ECHO && (!variant || variant == 10);
        CHECK(push(WO) == (accept ? 2 : 0));
        CHECK((d.next_allowed[1] != 0) == accept);
        if (accept) CHECK(!d.used && !h.used && d.token_frames[0] == 0);
    }
    for (unsigned mode = 0; mode < 3; ++mode)
    for (unsigned gap = 7; gap <= 8; ++gap)
    for (unsigned close = 0; close <= 1; ++close) {
        r1_history_reset(&h, &d);
        CHECK(!(mode == 1 ? step(OTHER, XIAO, 1) : push(XIAO)));
        for (unsigned n = 1; n < gap; ++n) CHECK(!push(0));
        CHECK(!step(WO, OTHER, close ? 4.0 : 4.001));
        if (mode == 2) CHECK(!push(0) && !push(WO));
        CHECK(!push(XIAO));
        int enabled = mode == 0 || (mode == 1 ? R1_COMPETITOR : R1_REPEAT_REPAIR);
        int veto = gap > 7 && (R1_K2_RHYTHM || (R1_K2_AMBIGUOUS && close));
        CHECK(push(WO) == (enabled && !veto ? 2 : 0));
        CHECK((d.next_allowed[1] != 0) == (enabled && !veto));
        if (enabled && veto) {
            if (R1_K2_CONSUME) {
                CHECK(!h.used && !d.used && d.previous == WO);
                CHECK(!push(WO) && !push(XIAO) && !push(WO));
            }
            CHECK(!push(XIAO) && push(WO) == 2);
        }
    }
    for (unsigned side = 0; side < 2; ++side)
    for (unsigned gap = 7; gap <= 17; ++gap)
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
        r1_history_reset(&h, &d);
        for (unsigned i = 0; i < 2; ++i) {
            if (!repeat && i != side) CHECK(!step(OTHER, XIAO, 1));
            else CHECK(!push(XIAO));
            if (i == side)
                for (unsigned j = 1; j < gap; ++j) CHECK(!push(0));
            int accept = i && (repeat ? R1_REPEAT_REPAIR : R1_COMPETITOR) &&
                         (!R1_K2_PAIR_LIMIT || gap <= 16) && (!R1_K2_RHYTHM || gap <= 7);
            CHECK(push(WO) == (accept ? 2 : 0));
            CHECK((d.next_allowed[1] != 0) == accept);
            if (!i && repeat) CHECK(!push(0) && !push(WO));
        }
    }
    for (unsigned k = 1; k <= 2; ++k)
    for (unsigned mode = 0; mode <= 4; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(k == 1 ? NI : XIAO) && !push(k == 1 ? HAO : WO));
        scores[0] = mode == 1 ? 7.999 : 8.0;
        CHECK(!push(XIAO));
        if (mode == 3) CHECK(!push(0));
        if (mode == 4) {
            scores[0] = 8.0;
            CHECK(!push(XIAO));
        }
        int veto = R1_WEAK_TRANSITION && !R1_HAO_COMPETITOR && k == 1 && !mode;
        CHECK(step(WO, XIAO, mode == 2 ? 2.001 : 2.0) == (veto ? 0 : (int)k));
        CHECK(!h.used && !d.used && (d.next_allowed[k-1] == 0) == veto);
        if (veto) CHECK(!push(NI) && !push(HAO) && !push(XIAO) && push(WO) == 1);
    }
    for (unsigned mode = 0; mode < 7; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(NI));
        CHECK(!step(HAO, mode == 1 ? NI : XIAO, mode == 2 ? 4.001 : 4.0));
        if (mode == 3) {
            r1_history_reset(&h, &d);
            CHECK(!push(NI) && !push(HAO));
        }
        scores[0] = mode == 4 ? 7.999 : 8.0;
        CHECK(!push(XIAO));
        if (mode == 5) CHECK(!push(0));
        int veto = R1_WEAK_TRANSITION && mode < 4 && (!R1_HAO_COMPETITOR || !mode);
        CHECK(step(WO, XIAO, mode == 6 ? 2.001 : 2.0) == (veto ? 0 : 1));
        CHECK(!h.used && !d.used && (d.next_allowed[0] == 0) == veto);
        if (veto) CHECK(!push(NI) && !push(HAO) && !push(XIAO) && push(WO) == 1);
    }
    for (unsigned gap = 7; gap <= 8; ++gap) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO) && !push(WO) && !push(OTHER) && !push(XIAO));
        for (unsigned n = 1; n < gap; ++n) CHECK(!push(0));
        CHECK(push(WO) == (R1_SPLIT_PAIR && (!R1_K2_RHYTHM || gap == 7) ? 2 : 0));
    }
    const unsigned middle[] = {XIAO, OTHER, 1479, NI};
    for (unsigned j = 0; j < 4; ++j)
    for (unsigned left = 1; left <= 4; ++left)
    for (unsigned right = 2; right <= 5; ++right)
    for (unsigned outer = 10; outer <= 11; ++outer) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        for (unsigned n = 1; n < outer; ++n) CHECK(!push(0));
        CHECK(!push(WO));
        for (unsigned n = 1; n < left; ++n) CHECK(!push(0));
        CHECK(!push(middle[j]));
        for (unsigned n = 1; n < right; ++n) CHECK(!push(0));
        CHECK(!push(XIAO));
        for (unsigned n = 1; n < outer; ++n) CHECK(!push(0));
        int accept = R1_SPLIT_PAIR && outer <= 10 && left + right <= 5 &&
                     (j == 0 || (j == 1 && left <= 2 && right <= 3));
        CHECK(push(WO) == (accept ? 2 : 0));
        CHECK((d.next_allowed[1] != 0) == accept && !d.next_allowed[0]);
        if (accept) {
            CHECK(!h.used && !d.used && d.token_frames[0] == 0);
            CHECK(!push(XIAO) && !push(WO) && !push(OTHER) && !push(XIAO) && !push(WO));
        }
    }
    for (unsigned k = 1; k <= 2; ++k) {
        unsigned tokens[] = {k == 1 ? NI : XIAO, k == 1 ? HAO : WO, XIAO, WO};
        for (unsigned pos = 0; pos <= 2; pos += 2) {
            for (unsigned gap = 15; gap <= 16; ++gap) {
                for (int substitute = 0; substitute <= 1; ++substitute) {
                    r1_history_reset(&h, &d);
                    int hit = 0;
                    for (unsigned j = 0; j < 4; ++j) {
                        if (j == pos + 1)
                            for (unsigned t = 1; t < gap; ++t) CHECK(!push(0));
                        hit = substitute && j == pos ? step(OTHER, tokens[j], 1) : push(tokens[j]);
                        if (j < 3) CHECK(!hit);
                    }
                    int accept = !substitute || (R1_COMPETITOR && (!R1_PAIR_GAP || gap <= 15));
                    if (k == 2 && R1_K2_RHYTHM) accept = 0;
                    CHECK(hit == (accept ? (int)k : 0));
                    CHECK((d.next_allowed[k - 1] != 0) == accept);
                    if (!accept) {
                        CHECK(!push(NI) && !push(HAO) && !push(XIAO));
                        CHECK(push(WO) == 1);
                    }
                }
            }
        }
    }
    const unsigned rivals[] = {1164, 1479, OTHER};
#if R1_HUA_GAP
    for (int mode = 0; mode < 9; ++mode) {
        r1_history_reset(&h, &d);
        d.next_allowed[0] = 2;
        CHECK(!push(mode == 8 ? XIAO : NI));
        for (int i = 1; i < (mode == 1 ? 8 : 6); ++i) CHECK(!push(0));
        CHECK(!push(mode == 8 ? WO : HAO));
        for (int i = 1; i < (mode == 2 ? 8 : 7); ++i) CHECK(!push(0));
        CHECK(!push(XIAO));
        if (mode == 6) r1_history_reset(&h, &d);
        if (mode == 7) d.next_allowed[0] = 50;
        for (int i = 1; i < (mode == 3 ? 9 : 10); ++i) CHECK(!push(0));
        int expected = mode == 8 ? 2 : (mode >= 1 && mode <= 5);
        CHECK(step(WO, mode == 4 ? OTHER : 2330, mode == 5 ? 4.01 : 4) == expected);
        if (!mode) {
            CHECK(!h.used && !d.used && d.next_allowed[0] == 2);
            CHECK(!push(NI) && !push(HAO) && !push(XIAO) && push(WO) == 1);
        }
        if (mode == 7) CHECK(d.next_allowed[0] == 50);
    }
#endif
    for (unsigned i = 0; i < 2; ++i) {
        r1_history_reset(&h, &d);
        CHECK(!push(NI) && !push(HAO) && !push(XIAO));
        scores[1164] = 9.25;
        scores[1479] = i ? 8.999 : 9.0;
        const int reject = R1_WU_PAIR && (!i || R1_WU_MAX || R1_WU_NOON);
        CHECK(step(WO, OTHER, 0.25) == !reject);
        CHECK(!h.used && !d.used && (d.next_allowed[0] == 0) == reject);
        scores[1164] = scores[1479] = 0;
    }
    for (unsigned outside = 0; outside < 2; ++outside) {
        r1_history_reset(&h, &d);
        CHECK(!push(NI) && !push(HAO) && !push(XIAO));
        int reject = R1_WU_MARGIN && !outside;
        CHECK(step(WO, 1479, outside ? 4.501 : 4.5) == 1);
        r1_history_reset(&h, &d);
        CHECK(!push(NI) && !push(HAO) && !push(XIAO));
        scores[1164] = outside ? 8.499 : 8.5;
        scores[1479] = 9.5;
        CHECK(step(WO, OTHER, 0.25) == !(reject || R1_WU_MAX));
        scores[1164] = scores[1479] = 0;
    }
    const unsigned wu[] = {1164, 1229, 1479};
    for (unsigned i = 0; i < 3; ++i)
    for (unsigned outside = 0; outside < 2; ++outside) {
        r1_history_reset(&h, &d);
        CHECK(!push(NI) && !push(HAO) && !push(XIAO));
        scores[wu[i]] = outside ? 6.999 : 7.0;
        int reject = (R1_WU_MAX || (R1_WU_NOON && i == 0)) && !outside;
        CHECK(step(WO, OTHER, 0.5) == !reject);
        scores[wu[i]] = 0;
        CHECK(!h.used && !d.used && (d.next_allowed[0] == 0) == reject);
        CHECK(!push(NI) && !push(HAO) && !push(XIAO) && push(WO) == reject);
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO) && !push(WO) && !push(XIAO) && step(WO, wu[i], 3) == 2);
    }
    for (unsigned mode = 0; mode < 3; ++mode) {
        r1_history_reset(&h, &d);
        d.next_allowed[0] = 2;
        CHECK(!push(NI) && !push(HAO) && !push(XIAO));
        scores[1164] = scores[1479] = mode ? 8 : 9;
        scores[1229] = mode == 2 ? 8 : 9.25;
        int reject = R1_WU_MAX || (R1_WU_PAIR && !mode);
        CHECK(step(WO, OTHER, 0.25) == !reject);
        CHECK((d.next_allowed[0] == 2) == reject);
        scores[1164] = scores[1479] = scores[1229] = 0;
    }
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned gap = 4; gap <= 5; ++gap) {
            r1_history_reset(&h, &d);
            CHECK(!push(NI) && !push(HAO) && !push(XIAO));
            int reject = R1_WU_GUARD && i < 2 && gap == 4;
            CHECK(step(WO, rivals[i], gap) == !reject);
            CHECK(!h.used && !d.used && (d.next_allowed[0] == 0) == reject);
            CHECK(!push(NI) && !push(HAO) && !push(XIAO) && push(WO) == reject);
        }
    }
    r1_history_reset(&h, &d);
    CHECK(!push(NI) && !push(HAO) && !step(OTHER, XIAO, 2));
    CHECK(step(WO, 1479, 2) == (R1_COMPETITOR && !R1_WU_GUARD));
    r1_history_reset(&h, &d);
    CHECK(!push(XIAO) && !push(WO) && !push(XIAO) && step(WO, 1479, 2) == 2);
    for (int i = 0; i < 2; ++i) {
        r1_history_reset(&h, &d);
        CHECK(!push(NI) && !push(HAO) && !step(OTHER, XIAO, 4 + i));
        CHECK(push(WO) == (R1_COMPETITOR && !i));
        CHECK(!push(WO));
    }
    r1_history_reset(&h, &d);
    CHECK(!step(OTHER, NI, 1) && !push(HAO) && !step(OTHER, XIAO, 1) && !push(WO));
    r1_history_reset(&h, &d);
    CHECK(!push(NI) && !push(HAO) && !push(XIAO) && !step(OTHER, WO, 1));
    r1_history_reset(&h, &d);
    CHECK(!push(XIAO) && !push(WO) && !push(XIAO) && !step(OTHER, WO, 1));
    r1_history_reset(&h, &d);
    CHECK(!push(NI) && !step(XIAO, HAO, 1) && !push(XIAO) && !push(WO));
    r1_history_reset(&h, &d);
    CHECK(!push(XIAO) && !step(OTHER, WO, 1) && !push(XIAO) && !push(WO));
    r1_history_reset(&h, &d);
    CHECK(!push(NI) && !push(HAO));
    r1_history_reset(&h, &d);
    CHECK(!step(OTHER, XIAO, 1) && !push(WO));
    for (int gap = 5; gap <= 7; ++gap) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO) && !push(WO));
        for (int i = 1; i < gap; ++i) CHECK(!push(0));
        CHECK(!push(WO) && !push(XIAO));
        const int accept = R1_REPEAT_REPAIR && (gap == 5 || (R1_REPEAT_SIX && gap == 6));
        CHECK(push(WO) == (accept ? 2 : 0));
        if (accept) {
            CHECK(!h.used && !d.used && d.token_frames[0] == 0);
            CHECK(!push(XIAO) && !push(WO) && !push(XIAO) && !push(WO));
        }
    }
    r1_history_reset(&h, &d);
    CHECK(!push(XIAO) && !push(WO) && !push(0) && !push(WO));
    for (int j = 0; j < 22; ++j) CHECK(!push(0));
    CHECK(!push(XIAO) && push(WO) == (R1_REPEAT_REPAIR && !R1_K2_GAP ? 2 : 0));
    r1_history_reset(&h, &d);
    CHECK(!push(NI) && !push(HAO) && !push(XIAO) && push(WO) == 1);
    CHECK(!h.used && !d.used);
    CHECK(!push(XIAO) && !push(WO));
#if R1_WEAK_REPEAT
#if R1_K2_CONTEXT
#if R1_K2_ALT_CONTEXT
    for (unsigned gap = 12; gap <= 13; ++gap) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO) && !step(WO, OTHER, 1));
        for (unsigned j = 1; j < gap; ++j) CHECK(!push(0));
        CHECK(!step(111, XIAO, 1));
        CHECK(push(WO) == (gap == 12 ? 2 : 0));
        if (gap == 13) {
            CHECK(!d.next_allowed[1] && !push(XIAO) && push(WO) == 2);
            CHECK(d.token_frames[0] == gap + 1);
        }
    }
#endif
#if R1_K2_SPLIT_ONSET
    for (unsigned mode = 0; mode < 6; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO) && !push(0) && !push(0) && !step(WO, OTHER, mode == 5 ? 1 : 2.8));
        scores[0] = mode == 1 ? 6.99 : 7;
        CHECK(!push(XIAO) && !push(0));
        scores[0] = mode == 2 ? 6.99 : 7;
        CHECK(!push(XIAO) && !push(0));
        scores[0] = mode == 3 ? 7 : 0;
        CHECK(!push(XIAO) && !push(0) && !push(0) && !push(0));
        scores[0] = mode == 4 ? 7 : 6.99;
        CHECK(push(WO) == (R1_K2_TRIPLE_X && !mode ? 2 : 0));
        scores[0] = 0;
    }
    for (unsigned mode = 0; mode < 4; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO));
        scores[0] = mode == 1 ? 8.99 : 9;
        CHECK(!push(WO));
        CHECK(!push(mode == 2 ? 0 : WO) && !push(0) && !push(0));
        CHECK(!push(XIAO) && !push(0));
        if (mode == 3) CHECK(!push(0));
        CHECK(!push(XIAO) && push(WO) == (mode == 0 ? 2 : 0));
    }
#endif
#if R1_K2_REPEAT_RAPID
    for (unsigned mode = 0; mode < 5; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO) && !push(WO) && !push(XIAO) && push(WO) == 2);
        uint64_t end = d.next_allowed[1];
        unsigned wait = mode == 2 ? 9 : 10;
        for (unsigned i = 1; i < wait; ++i) CHECK(!push(0));
        CHECK(!push(XIAO) && !push(WO) && !push(0));
        CHECK(!step(WO, OTHER, mode == 3 ? 1 : 6));
        while (d.next_frame + 1 < end - (mode == 1 ? 21 : 20)) CHECK(!push(0));
        CHECK(!push(XIAO));
        CHECK(step(WO, OTHER, mode == 4 ? 4 : 6) == (!mode ? 2 : 0));
        CHECK(d.next_allowed[1] == (mode ? end : d.next_frame - 1 + FSMN_REFRACTORY_FRAMES));
    }
#endif
    r1_history_reset(&h, &d);
    CHECK(!push(XIAO) && !push(WO));
    for (unsigned j = 1; j < 5; ++j) CHECK(!push(0));
    scores[0] = 9;
    CHECK(!push(WO));
    for (unsigned j = 1; j < 13; ++j) CHECK(!push(0));
    CHECK(!push(XIAO) && push(WO) == 2 && d.token_frames[0] == 0);
    for (unsigned mode = 0; mode < 4; ++mode)
    for (unsigned gap = 12; gap <= 13; ++gap) {
        r1_history_reset(&h, &d);
        d.next_allowed[0] = 100;
        CHECK(!push(XIAO));
        scores[0] = mode == 1 ? 9 : 0;
        CHECK(!step(WO, OTHER, mode >= 2 ? 1 : 1.01));
        scores[0] = 0;
        for (unsigned j = 1; j < gap; ++j) CHECK(!push(j == 1 && mode == 3 ? WO : 0));
        CHECK(!push(XIAO));
        if ((mode == 1 || mode == 2) && gap > 12) {
            CHECK(!push(WO) && !d.next_allowed[1]);
            CHECK(!push(XIAO) && push(WO) == 2);
            CHECK(d.token_frames[0] == gap + 1);
        } else CHECK(push(WO) == 2);
        CHECK(d.next_allowed[0] == 100);
    }
#endif
    for (unsigned triple = 0; triple <= 1; ++triple)
    for (unsigned mode = 0; mode <= 4; ++mode) {
        r1_history_reset(&h, &d);
        CHECK(!push(XIAO) && !push(WO));
        unsigned gap = triple ? 2 : (mode == 2 ? 7 : 6);
        for (unsigned j = 1; j < gap; ++j) CHECK(!push(0));
        scores[0] = mode == 1 ? 8.99 : 9.0;
        CHECK(!push(WO));
        scores[0] = 0;
        if (triple) {
            CHECK(!push(0));
            if (mode == 2) CHECK(!push(0) && !push(0));
            CHECK(!push(WO));
        }
        if (mode == 3) r1_history_reset(&h, &d);
        if (mode == 4) d.next_allowed[1] = 100;
        CHECK(!push(XIAO) && push(WO) == (!mode ? 2 : 0));
        if (!mode) CHECK(!h.used && !d.used && d.token_frames[0] == 0);
        if (mode == 4) CHECK(d.next_allowed[1] == 100);
    }
#endif
    for (unsigned delay = 40; delay <= 50; ++delay) {
        r1_history_reset(&h, &d);
        CHECK(!push(NI) && !push(HAO) && !push(XIAO) && push(WO) == 1);
        for (unsigned j = 1; j < delay - 3; ++j) CHECK(!push(0));
        CHECK(!push(NI) && !push(HAO) && !step(OTHER, XIAO, 1));
        CHECK(push(WO) == (delay == 50 && R1_COMPETITOR));
    }
    return 0;
}

int main(void) {
    double y[] = {0, 1, 1, 1, 1, 1, 1};
    CHECK(r1_packed_best(y) == 1);
    y[R1_OTHER_ID] = 2600;
    CHECK(r1_packed_best(y) == NI);
    y[0] = 1;
    CHECK(r1_packed_best(y) == 0);
    CHECK(!exercise());
    packed = 1;
    CHECK(!exercise());
    return 0;
}
