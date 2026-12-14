#include "fsmn_detector.h"
#include <stdio.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d: %s\n",__LINE__,#x); return 1; } } while (0)
enum { NI = 1027, HAO = 1401, XIAO = 1462, WO = 2093 };
static int step(fsmn_detector *d, unsigned token) {
    return fsmn_detector_step(d, d->next_frame, token);
}
int main(void) {
    fsmn_detector d;
#if R1_K2_PAIR_LIMIT
    const unsigned slow[][4] = {
        {8,23,8,0}, {9,23,9,1}, {9,27,11,1}, {11,28,9,0},
        {10,28,13,0}, {14,36,12,1}, {13,37,14,0}, {16,34,16,1}, {16,34,17,0}
    };
    for (unsigned i = 0; i < sizeof slow / sizeof slow[0]; ++i) {
        for (unsigned blocked = 0; blocked < 2; ++blocked) {
            fsmn_detector_init(&d);
            d.next_allowed[1] = blocked ? 120 : 1;
            CHECK(!step(&d, XIAO));
            for (unsigned j = 0; j < 3; ++j) {
                for (unsigned k = 1; k < slow[i][j]; ++k) CHECK(!step(&d, 0));
                int hit = j == 2 && R1_K2_SLOW && slow[i][3] && !blocked;
                CHECK(step(&d, j == 1 ? XIAO : WO) == (hit ? 2 : 0));
                CHECK(d.next_allowed[1] == (hit ? d.next_frame - 1 + FSMN_REFRACTORY_FRAMES :
                                            (blocked ? 120 : 1)));
            }
        }
    }
#endif
    for (unsigned gap = 20; gap <= 21; ++gap) {
        fsmn_detector_init(&d);
        CHECK(!step(&d, NI) && !step(&d, HAO) && !step(&d, XIAO));
        for (unsigned j = 1; j < gap; ++j) CHECK(!step(&d, 0));
        int reject = R1_K1_TAIL_LIMIT && gap > 20;
        CHECK(step(&d, WO) == !reject);
        CHECK((d.next_allowed[0] == 0) == reject);
        CHECK(!d.next_allowed[1]);
    }
    for (unsigned side = 0; side < 2; ++side)
    for (unsigned gap = 7; gap <= 17; ++gap) {
        fsmn_detector_init(&d);
        for (unsigned i = 0; i < 2; ++i) {
            CHECK(!step(&d, XIAO));
            if (side == i)
                for (unsigned j = 1; j < gap; ++j) CHECK(!step(&d, 0));
            int reject = (R1_K2_PAIR_LIMIT && gap > 16) || (R1_K2_RHYTHM && gap > 7);
            CHECK(step(&d, WO) == (i && !reject ? 2 : 0));
            CHECK((d.next_allowed[1] == 0) == (!i || reject));
            if (i && reject) {
                CHECK(!step(&d, XIAO));
                CHECK(step(&d, WO) == (side ? 0 : 2));
                CHECK(!step(&d, XIAO));
                CHECK(step(&d, WO) == (side ? 2 : 0));
            }
        }
    }
    for (unsigned gap = 12; gap <= 21; ++gap) {
        fsmn_detector_init(&d);
        CHECK(step(&d, 0) == 0);
        CHECK(step(&d, NI) == 0);
        CHECK(step(&d, HAO) == 0);
        for (unsigned j = 1; j < gap; ++j) CHECK(step(&d, 0) == 0);
        CHECK(step(&d, XIAO) == 0);
        int reject = R1_K1_GAP && gap > R1_K1_LIMIT;
        CHECK(step(&d, WO) == !reject);
        CHECK(d.token_frames[0] == 1);
        CHECK((d.next_allowed[0] == 0) == reject);
        CHECK(step(&d, WO) == 0);
        CHECK(step(&d, XIAO) == 0);
        int reuse = reject || !R1_DISJOINT;
        CHECK(step(&d, WO) == (reuse ? 2 : 0));
        CHECK(step(&d, XIAO) == 0);
        CHECK(step(&d, WO) == (reuse ? 0 : 2));
        CHECK(step(&d, XIAO) == 0);
        CHECK(step(&d, WO) == 0);
    }
    for (unsigned gap = 22; gap <= 31; ++gap) {
        fsmn_detector_init(&d);
        CHECK(step(&d, XIAO) == 0 && step(&d, WO) == 0);
        for (unsigned j = 1; j < gap; ++j) CHECK(step(&d, 0) == 0);
        int reject = R1_K2_GAP && gap > 22;
        CHECK(step(&d, XIAO) == 0 && step(&d, WO) == (reject ? 0 : 2));
        CHECK((d.next_allowed[1] == 0) == reject && d.next_allowed[0] == 0);
        CHECK(step(&d, XIAO) == 0 && step(&d, WO) == (reject ? 2 : 0));
    }
    CHECK(step(&d, FSMN_VOCABULARY_SIZE) == -1);
    /* Exercise early repeat without stretching either syllable pair. */
    for (unsigned delay = 29; delay <= 50; ++delay) {
        fsmn_detector_init(&d);
        CHECK(!step(&d, XIAO) && !step(&d, WO));
        CHECK(!step(&d, XIAO) && step(&d, WO) == 2);
        for (unsigned j = 1; j < delay - 3; ++j) CHECK(!step(&d, 0));
        CHECK(!step(&d, XIAO) && !step(&d, WO) && !step(&d, XIAO));
        int accept = delay == 50 || (R1_FAST_REPEAT && delay >= 40) ||
                     (R1_K2_RAPID && delay >= 30);
        CHECK(step(&d, WO) == (accept ? 2 : 0));
    }
    for (int k = 1; k <= 2; ++k) {
        unsigned a = k == 1 ? NI : XIAO;
        unsigned b = k == 1 ? HAO : WO;
        for (unsigned delay = 29; delay <= 50; ++delay) {
            for (unsigned spacing = 1; spacing <= 6; spacing += 5)
            for (unsigned onset = 9; onset <= 10; ++onset) {
                fsmn_detector_init(&d);
                CHECK(!step(&d, a) && !step(&d, b) && !step(&d, XIAO));
                CHECK(step(&d, WO) == k);
                for (unsigned j = 1; j < onset; ++j) CHECK(!step(&d, 0));
                CHECK(!step(&d, a));
                for (unsigned j = 1; j < spacing; ++j) CHECK(!step(&d, 0));
                CHECK(!step(&d, b));
                for (unsigned j = 1; j < spacing; ++j) CHECK(!step(&d, 0));
                CHECK(!step(&d, XIAO));
                for (unsigned j = onset + spacing * 2 + 1; j < delay; ++j) CHECK(!step(&d, 0));
                unsigned minimum = R1_K2_RAPID && k == 2 ? 30 : 40;
                int accept = delay == 50 || (R1_FAST_REPEAT && delay >= minimum && onset >= 10);
                unsigned last = delay - onset - spacing * 2;
                if (k == 1 && R1_K1_TAIL_LIMIT && last > 20) accept = 0;
                if (k == 2 && ((R1_K2_PAIR_LIMIT && last > 16) ||
                               (R1_K2_RHYTHM && last > spacing + 6))) accept = 0;
                CHECK(step(&d, WO) == (accept ? k : 0));
                CHECK(d.next_allowed[k - 1] == 53u + (accept ? delay : 0));
                CHECK(!d.next_allowed[2 - k]);
            }
        }
    }
    return 0;
}
