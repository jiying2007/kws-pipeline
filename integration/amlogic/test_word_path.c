#include "r1_word_path.h"

#include <stdio.h>
#include <string.h>

#include "fsmn_detector.h"

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        return 1; \
    } \
} while (0)

enum { NI = 1027, HAO = 1401, XIAO = 1462, WO = 2093, WU = 1229, HOUSE = 1479 };

static int step(r1_word_path *path, unsigned frame, unsigned token,
                unsigned rival, float rival_score, int original, uint64_t *first)
{
    float logits[FSMN_VOCABULARY_SIZE];
    for (unsigned i = 0; i < FSMN_VOCABULARY_SIZE; ++i) {
        logits[i] = -12.0f;
    }
    logits[token] = 0.0f;
    if (rival) {
        logits[rival] = rival_score;
    }
    return r1_word_path_step(path, frame, token, logits, original, first);
}

static int phrase(r1_word_path *path, unsigned offset, const unsigned *tokens,
                  unsigned rival, float score, int original, uint64_t *first)
{
    for (unsigned i = 0; i < 12; ++i) {
        unsigned token = i % 4 == 0 ? tokens[i / 4] : 0;
        if (step(path, offset + i, token, 0, 0, 0, first) != 0) {
            return -1;
        }
    }
    return step(path, offset + 12, tokens[3], rival, score, original, first);
}

#ifdef R1_ADLA_RESEARCH_K2_REPEAT_PENDING
static int repeated_phrase(r1_word_path *path, uint64_t *first)
{
    const unsigned tokens[] = {XIAO, WO, WO, XIAO, WO};
    for (unsigned f = 0; f <= 16; ++f) {
        const unsigned token = f % 4 == 0 ? tokens[f / 4] : 0;
        if (step(path, f, token, 0, 0, 0, first) != 0) {
            return -1;
        }
    }
    return path->repeat_pending;
}
#endif

#ifdef R1_ADLA_RESEARCH_K2_SOFT_PATH
static int soft_phrase(r1_word_path *path, uint64_t *first)
{
    const unsigned tokens[13] = { [0] = XIAO, [8] = XIAO, [12] = WO };
    for (unsigned f = 0; f <= 12; ++f) {
        const unsigned rival = f == 4 ? WO : 0;
        if (step(path, f, tokens[f], rival, -3.0f, 0, first) != 0) {
            return -1;
        }
    }
    return path->soft_pending;
}
#endif

#ifdef R1_ADLA_RESEARCH_K1_FORWARD
static int forward_phrase(r1_word_path *path, unsigned weak, float ending_rival, uint64_t *first)
{
    const unsigned tokens[13] = { [0] = NI, [4] = HAO, [8] = XIAO, [12] = WO };
    for (unsigned frame = 0; frame <= 12; ++frame) {
        const unsigned rival = frame == weak ? tokens[frame] : 0;
        const unsigned token = rival ? 0 : tokens[frame];
        if (step(path, frame, token, frame == 12 ? HOUSE : rival,
                 frame == 12 ? ending_rival : -3.0f, 0, first)) {
            return -1;
        }
    }
    return path->forward_pending;
}
#endif

int main(void)
{
    const unsigned k1[] = {NI, HAO, XIAO, WO};
    const unsigned k2[] = {XIAO, WO, XIAO, WO};
    r1_word_path path = {0};
    uint64_t first = 0;

    for (unsigned i = 0; i < 37; ++i) {
        CHECK(step(&path, i, 0, 0, 0, 0, &first) == 0);
    }
    /* Ring wrap, and the exact competitor-path threshold. */
    CHECK(phrase(&path, 37, k1, HOUSE, -4.0f, 0, &first) == 1);
    CHECK(first == 37);
    first = 37;
    CHECK(step(&path, 50, WO, 0, 0, 1, &first) == 0);
    for (unsigned i = 51; i <= 53; ++i) {
        CHECK(step(&path, i, 0, 0, 0, 0, &first) == 0);
    }
    /* A separate original event remains authoritative. */
    first = 52;
    CHECK(step(&path, 54, WO, 0, 0, 1, &first) == 1);
    CHECK(first == 52);

    memset(&path, 0, sizeof(path));
    CHECK(phrase(&path, 0, k1, WU, -3.99f, 0, &first) == 0);
    memset(&path, 0, sizeof(path));
    CHECK(phrase(&path, 0, k2, HOUSE, -4.0f, 0, &first) == 2);
    CHECK(first == 0);
    memset(&path, 0, sizeof(path));
    CHECK(phrase(&path, 0, k2, NI, -2.99f, 0, &first) == 0);
    memset(&path, 0, sizeof(path));
    first = 1;
    CHECK(phrase(&path, 0, k2, 0, 0.0f, 2, &first) == 2);
    CHECK(first == 1);
    memset(&path, 0, sizeof(path));
    /* The greeting and trailing pair are individually strong but too far
     * apart for a supplemental K1. An existing detector event still wins. */
    const unsigned separated[24] = { [0] = NI, [4] = HAO, [16] = XIAO, [20] = WO };
    for (unsigned f = 0; f < 24; ++f) {
        CHECK(step(&path, f, separated[f], 0, 0, 0, &first) == 0);
    }
    first = 0;
    CHECK(step(&path, 24, WO, 0, 0, 1, &first) == 1);
#ifdef R1_ADLA_RESEARCH_K2_REPEAT_PENDING
    memset(&path, 0, sizeof(path));
    CHECK(repeated_phrase(&path, &first) == 1);
    CHECK(step(&path, 17, 0, 0, 0, 0, &first) == 2);
    CHECK(first == 0);
    CHECK(step(&path, 18, 0, 0, 0, 0, &first) == 0);
    memset(&path, 0, sizeof(path));
    CHECK(repeated_phrase(&path, &first) == 1);
    first = 1;
    CHECK(step(&path, 17, 0, 0, 0, 2, &first) == 2 && first == 1);
    CHECK(step(&path, 18, 0, 0, 0, 0, &first) == 0);
    memset(&path, 0, sizeof(path));
    CHECK(repeated_phrase(&path, &first) == 1);
    memset(&path, 0, sizeof(path));
    CHECK(step(&path, 0, 0, 0, 0, 0, &first) == 0);
#endif
#ifdef R1_ADLA_RESEARCH_K2_SOFT_PATH
    memset(&path, 0, sizeof(path));
    CHECK(soft_phrase(&path, &first) == 1);
    CHECK(step(&path, 13, 0, 0, 0, 0, &first) == 2 && first == 0);
    CHECK(step(&path, 14, 0, 0, 0, 0, &first) == 0);
    memset(&path, 0, sizeof(path));
    CHECK(soft_phrase(&path, &first) == 1);
    first = 1;
    CHECK(step(&path, 13, 0, 0, 0, 2, &first) == 2 && first == 1);
    CHECK(step(&path, 14, 0, 0, 0, 0, &first) == 0);
    memset(&path, 0, sizeof(path));
    CHECK(soft_phrase(&path, &first) == 1);
#ifdef R1_ADLA_RESEARCH_K2_SOFT_RIVAL
    CHECK(step(&path, 13, 0, HOUSE, -5.0f, 0, &first) == 0);
    CHECK(path.next_allowed[1] == 0 && !path.soft_pending);
    CHECK(step(&path, 14, 0, 0, 0, 0, &first) == 0);
    memset(&path, 0, sizeof(path));
    CHECK(soft_phrase(&path, &first) == 1);
    CHECK(step(&path, 13, 0, WU, -5.0f, 0, &first) == 0);
    CHECK(path.next_allowed[1] == 0 && !path.soft_pending);
    memset(&path, 0, sizeof(path));
    CHECK(soft_phrase(&path, &first) == 1);
    CHECK(step(&path, 13, 0, HOUSE, -6.0f, 0, &first) == 2 && first == 0);
    memset(&path, 0, sizeof(path));
    CHECK(soft_phrase(&path, &first) == 1);
    first = 1;
    CHECK(step(&path, 13, 0, HOUSE, -5.0f, 2, &first) == 2 && first == 1);
#endif
    memset(&path, 0, sizeof(path));
    CHECK(step(&path, 0, 0, 0, 0, 0, &first) == 0);
#endif
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    memset(&path, 0, sizeof(path));
    CHECK(forward_phrase(&path, 8, -12.0f, &first) == 1);
    CHECK(step(&path, 13, 0, 0, 0, 0, &first) == 1 && first == 0);
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
    CHECK(path.forward_emitted);
#endif
    CHECK(step(&path, 14, 0, 0, 0, 0, &first) == 0);
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
    CHECK(!path.forward_emitted);
#endif
    memset(&path, 0, sizeof(path));
    CHECK(forward_phrase(&path, 8, -12.0f, &first) == 1);
    first = 1;
    CHECK(step(&path, 13, 0, 0, 0, 1, &first) == 1 && first == 1);
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
    CHECK(!path.forward_emitted);
#endif
    CHECK(step(&path, 14, 0, 0, 0, 0, &first) == 0);
    memset(&path, 0, sizeof(path));
    CHECK(forward_phrase(&path, 8, -12.0f, &first) == 1);
    memset(&path, 0, sizeof(path));
    CHECK(step(&path, 0, 0, 0, 0, 0, &first) == 0);
    memset(&path, 0, sizeof(path));
#ifdef R1_ADLA_RESEARCH_K1_WEAK_HAO
    CHECK(forward_phrase(&path, 4, -8.0f, &first) == 1);
    CHECK(step(&path, 13, 0, 0, 0, 0, &first) == 1 && first == 0);
    CHECK(step(&path, 14, 0, 0, 0, 0, &first) == 0);
    memset(&path, 0, sizeof(path));
    CHECK(forward_phrase(&path, 4, -7.99f, &first) == 0);
    CHECK(step(&path, 13, 0, 0, 0, 0, &first) == 0);
#else
    CHECK(forward_phrase(&path, 4, -8.0f, &first) == 0);
    CHECK(step(&path, 13, 0, 0, 0, 0, &first) == 0);
#endif
#endif
    return 0;
}
