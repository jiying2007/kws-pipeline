#define _POSIX_C_SOURCE 200809L
#include "observer.h"
#include "pcm_ctc.h"
#include <stdio.h>
#include <inttypes.h>
#include <assert.h>
#include <time.h>

/* Deterministic producer interleavings inside an in-flight inference. */
typedef unsigned MI_IPU_CHN;
enum { LOGITS = 10 };
static observer *queue;
static int mode, calls;
static float state[1];
static uint64_t now;
static uint64_t nanos(clockid_t id) { (void)id; return now; }
static int app_alive(void) { return 1; }
static int16_t x[1536];

static int invoke(unsigned ch, const float *features, float *scores, uint64_t *elapsed) {
    (void)ch;
    assert(isfinite(features[0]));
    *elapsed = 1;
    calls++;
    if (mode == 2 && calls == 1) {
        obs_stamp s = {.sequence=3, .capture_ms=45, .due_ns=1, .eof=1, .offered_ns=1};
        assert(obs_send(queue, s, x, 1440) == 1);
        obs_finish(queue);
    }
    if (mode == 2 && calls == 2) assert(state[0] == 0);
    state[0] = 1;
    memset(scores, 0, 10*sizeof(float));
    scores[calls == 1 ? 1 : 3] = scores[calls == 1 ? 7 : 9] = 10;
    if (calls == 2 && mode == 1) obs_enable(queue, 0);
    if (calls == 2 && mode == 3) now += 160000001;
    return 0;
}

#include "observer_consumer.h"

int main(void) {
    assert(expired(10, 0) && expired(1, 2));
    assert(!expired(160000001, 1) && expired(160000002, 1));
    assert(!expired(UINT64_MAX, UINT64_MAX-1));
    for (mode = 0; mode <= 3; mode++) {
        queue = obs_create();
        assert(queue);
        obs_enable(queue, 1);
        calls = 0;
        now = 1;
        obs_stamp s = {.sequence=1, .due_ns=1, .offered_ns=1};
        assert(obs_send(queue, s, x, 0) == -1);
        assert(obs_send(queue, s, x, 3074) == -1);
        assert(obs_send(queue, s, x, 3) == -1);
        assert(obs_send(queue, s, x, mode == 2 ? 1440 : 2720) == 1);
        if (mode != 2) obs_finish(queue);
        FILE *file = tmpfile();
        assert(file && consume(queue, 0, file) == (mode == 3));
        assert(calls == 2);
        rewind(file);
        char line[128];
        int hits = 0;
        while (fgets(line, sizeof line, file))
            if (*line == 'E') {
                assert(!strcmp(line, "E 0 1 1360\n"));
                hits++;
            }
        assert(hits == (mode == 0));
        fclose(file);
        obs_destroy(queue);
    }
    return 0;
}
