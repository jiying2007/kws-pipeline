/* Host-only ABI: exercise the production-independent feeder and consumer with
 * a synchronous packed ONNX callback. Does not link any device libraries. */
#define _POSIX_C_SOURCE 200809L
#include "replay_clock.h"
#define IFORD_IPU_CLIENT_H
#define main unused_replay_main
enum { LOGITS = 10 };
typedef int (*MI_IPU_CHN)(const float *, float *, float *);
#ifdef IFORD_HOST_VOTE
#include "observer_vote.h"
#include "pcm_ctc.h"
enum { PATHS = 3 };
static float aux[2][10];
static unsigned host_vote(r5_decoder *d, const float *scores, unsigned i) {
    static r5_decoder others[2];
    static observer_vote votes;
    unsigned frame = d->frame;
    if (!frame) {
        memset(others, 0, sizeof others);
        memset(&votes, 0, sizeof votes);
    }
    unsigned hit = vote_accept(&votes, frame, 0, r5_accept(d, scores + 5*i));
    for (unsigned path = 1; path < PATHS; path++) {
        unsigned word = r5_accept(&others[path-1], aux[path-1]+5*i);
        unsigned next = vote_accept(&votes, frame, path, word);
        if (next && !hit) hit = next;
    }
    return hit;
}
#else
enum { PATHS = 1 };
#endif
static float state[PATHS][254*64];
int q7_paths(void) { return PATHS; }

static int invoke(MI_IPU_CHN ch, const float *x, float *scores, uint64_t *duration) {
    uint64_t start = nanos(CLOCK_MONOTONIC);
    int rc = ch(x, state[0], scores);
#ifdef IFORD_HOST_VOTE
    for (unsigned i = 1; i < PATHS && !rc; i++)
        rc = ch(x, state[i], aux[i-1]);
#endif
    *duration = nanos(CLOCK_MONOTONIC) - start;
    return rc;
}

static int run(char *model, FILE *src, FILE *dst, uint32_t count) {
    (void)model; (void)src; (void)dst; (void)count;
    return 1;
}

#include "../integration/iford/observer_replay.c"
#undef main

int q7_host(MI_IPU_CHN ch, const char *input, const char *output) {
    if (!ch) return 1;
    FILE *src = fopen(input, "rb");
    if (!src) return 1;
    uint32_t header[2];
    int rc = 1;
    if (fread(header, sizeof header, 1, src) && header[0] == 0x354d4350 &&
        header[1] && header[1] <= 128) {
        FILE *dst = fopen(output, "wx");
        if (dst) {
            epoch = nanos(CLOCK_MONOTONIC) + 200000000;
            rc = replay(ch, src, dst, header[1]);
            if (fclose(dst)) rc = 1;
        }
    }
    fclose(src);
    return rc;
}
