#include "r1_phrase_policy.h"
#include "r1_bu_veto.h"

#include <stdio.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        return 1; \
    } \
} while (0)

enum { BLANK = 0, NI = 1027, HAO = 1401, XIAO = 1462, WO = 2093, WU = 1229 };

static int step(fsmn_detector *detector, r1_phrase_policy *recovery, unsigned best,
                float wo, float wu, uint64_t *first)
{
    float logits[FSMN_VOCABULARY_SIZE] = {0};
    logits[best] = 10.0f;
    logits[WO] = wo;
    logits[WU] = wu;
    return r1_phrase_step(detector, recovery, detector->next_frame, best, logits, first);
}

int main(void)
{
    unsigned char bu = 0;
    CHECK(!r1_bu_veto_step(&bu, 12.0f, 3.9f));
    CHECK(r1_bu_veto_step(&bu, 12.0f, 4.0f));
    for (unsigned frame = 0; frame < 3; ++frame) {
        CHECK(r1_bu_veto_step(&bu, 12.0f, 3.9f));
    }
    CHECK(!r1_bu_veto_step(&bu, 12.0f, 3.9f));

    fsmn_detector detector;
    r1_phrase_policy recovery = {0};
    uint64_t first = 0;
    fsmn_detector_init(&detector);

    CHECK(step(&detector, &recovery, NI, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, HAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, WO, 10, 8, &first) == 0);
    CHECK(detector.next_allowed[0] == 0);
    CHECK(step(&detector, &recovery, NI, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, HAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, WO, 10, 7, &first) == 1);
    CHECK(first == 4 && detector.next_allowed[0] == 7 + FSMN_REFRACTORY_FRAMES);

    /* A weak interior WO survives when the terminal WO confirms the exact phrase. */
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, WO, 10, 9, &first) == 0);
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, WO, 10, 6, &first) == 2);
    CHECK(first == 8 && detector.next_allowed[1] == 11 + FSMN_REFRACTORY_FRAMES);

    fsmn_detector_init(&detector);
    recovery = (r1_phrase_policy){0};
    CHECK(step(&detector, &recovery, NI, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, HAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, BLANK, 9, 5, &first) == 0);
    CHECK(step(&detector, &recovery, WO, 10, 8, &first) == 1);
    CHECK(first == 0 && detector.next_allowed[0] == 4 + FSMN_REFRACTORY_FRAMES);

    /* This K2 needs recovery because the first WO loses to blank. */
    fsmn_detector_init(&detector);
    recovery = (r1_phrase_policy){0};
    for (unsigned frame = 0; frame < 9; ++frame) {
        if (frame == 0 || frame == 6) {
            CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
        } else {
            CHECK(step(&detector, &recovery, BLANK, frame == 3 ? 9 : 0, 0, &first) == 0);
        }
    }
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 2);
    CHECK(first == 0 && detector.next_allowed[1] == 9 + FSMN_REFRACTORY_FRAMES);

    fsmn_detector_init(&detector);
    recovery = (r1_phrase_policy){0};
    CHECK(step(&detector, &recovery, NI, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, HAO, 0, 0, &first) == 0);
    for (unsigned frame = 0; frame < 17; ++frame) {
        CHECK(step(&detector, &recovery, BLANK, 0, 0, &first) == 0);
    }
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
#ifdef R1_ADLA_RESEARCH_K1_GREETING_GAP
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 0);
    CHECK(detector.next_allowed[0] == 0);
    CHECK(step(&detector, &recovery, NI, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, HAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 1);
    CHECK(first == 21);
#else
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 1);
    CHECK(first == 0);
#endif

    fsmn_detector_init(&detector);
    recovery = (r1_phrase_policy){0};
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    for (unsigned frame = 0; frame < 21; ++frame) {
        CHECK(step(&detector, &recovery, BLANK, 0, 0, &first) == 0);
    }
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 0);
    for (unsigned frame = 0; frame < 44; ++frame) {
        CHECK(step(&detector, &recovery, BLANK, 0, 0, &first) == 0);
    }
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
#ifdef R1_ADLA_RESEARCH_K2_REPETITION_GAP
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 0);
    CHECK(detector.next_allowed[1] == 0);
    CHECK(step(&detector, &recovery, NI, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 0);
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 2);
    CHECK(first == 70);
#else
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 2);
    CHECK(first == 0);
#endif

    fsmn_detector_init(&detector);
    recovery = (r1_phrase_policy){0};
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 0);
    for (unsigned frame = 0; frame < 44; ++frame) {
        CHECK(step(&detector, &recovery, BLANK, 0, 0, &first) == 0);
    }
    CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
    CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 2);
    CHECK(first == 0);

#ifdef R1_ADLA_RESEARCH_K2_WEAK_LONG_JOIN
    for (unsigned gap = 35; gap <= 36; ++gap) {
        for (unsigned variant = 0; variant < 4; ++variant) {
            fsmn_detector_init(&detector);
            recovery = (r1_phrase_policy){0};
            CHECK(step(&detector, &recovery, XIAO, variant & 1 ? 8.0f : 6.0f, 0, &first) == 0);
            CHECK(step(&detector, &recovery, WO, 10, variant & 2 ? 9.0f : 7.0f, &first) == 0);
            for (unsigned frame = 1; frame < gap; ++frame) {
                CHECK(step(&detector, &recovery, BLANK, 0, 0, &first) == 0);
            }
            CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
            const int rejected = gap == 36 && variant == 3;
            CHECK(step(&detector, &recovery, WO, 10, 0, &first) == (rejected ? 0 : 2));
            if (rejected) {
                CHECK(detector.next_allowed[1] == 0);
                CHECK(step(&detector, &recovery, NI, 0, 0, &first) == 0);
                CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
                CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 0);
                CHECK(step(&detector, &recovery, XIAO, 0, 0, &first) == 0);
                CHECK(step(&detector, &recovery, WO, 10, 0, &first) == 2);
            }
        }
    }
#endif

    return 0;
}
