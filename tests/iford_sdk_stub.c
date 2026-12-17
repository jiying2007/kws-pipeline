/* Host only. Substitute deterministic logits, retain real proc guard and queue. */
#define _POSIX_C_SOURCE 200809L
#define IFORD_IPU_CLIENT_H
#include "replay_clock.h"
#include <assert.h>
#include <stdatomic.h>
#include <sys/prctl.h>
typedef unsigned MI_IPU_CHN;
enum { LOGITS = 10 };
static float state[1];
static atomic_uint calls;
static int fault;
static int invoke(MI_IPU_CHN ch, const float *in, float *out, uint64_t *ns) {
    (void)ch;
    (void)in;
    *ns = 1;
    memset(out, 0, 10 * sizeof(float));
    unsigned first = state[0] ? 3 : 1;
    state[0] = 1;
    out[first] = out[6 + first] = 10;
    atomic_fetch_add(&calls, 1);
    return fault;
}
static int replay(MI_IPU_CHN, FILE *, FILE *, uint32_t);
static int run(char *model, FILE *src, FILE *dst, uint32_t n) {
    return strcmp(model, "ok") || replay(1, src, dst, n);
}
#include "../integration/iford/iford_kws.c"

static unsigned hits;
static void hit(void *ctx, unsigned stream, unsigned word, unsigned end, unsigned gen) {
    assert(ctx == &hits && stream == 3 && word == 1 && end == 1360 && gen > 1);
    hits++;
}

int main(void) {
    assert(!iford_kws_open("ok", getpid(), hit, &hits, NULL));
    assert(!prctl(PR_SET_NAME, "prog_pcr02"));
    assert(!iford_kws_open("bad", getpid(), hit, &hits, NULL));
    iford_kws *s = iford_kws_open("ok", getpid(), hit, &hits, NULL);
    assert(s && !iford_kws_open("ok", getpid(), hit, &hits, NULL));
    iford_frame f = {.stream=3};
    int16_t x[1360] = {0};
    assert(!iford_kws_push(s, f, x, sizeof x));
    iford_kws_enable(s, 1);
    assert(iford_kws_push(s, f, x, 3) == -1);
    assert(iford_kws_push(s, f, x, 1440) == 1);
    while (!atomic_load(&calls)) sched_yield();
    iford_kws_reset(s);
    f.eof = 1;
    assert(iford_kws_push(s, f, x, sizeof x) == 1);
    assert(!iford_kws_close(s, 1));
    assert(calls == 3 && hits == 1);
    s = iford_kws_open("ok", getpid(), hit, &hits, NULL);
    assert(s);
    fault = 1;
    iford_kws_enable(s, 1);
    assert(iford_kws_push(s, f, x, sizeof x) == 1);
    assert(iford_kws_close(s, 1) && hits == 1);
    s = iford_kws_open("ok", getpid(), hit, &hits, NULL);
    assert(s && !iford_kws_close(s, 0));
    /* The timing summary goes to stderr, leaving the Q7 format intact. */
    FILE *trace = tmpfile();
    assert(trace);
    fault = 0;
    s = iford_kws_open("ok", getpid(), hit, &hits, trace);
    assert(s);
    iford_kws_enable(s, 1);
    f.end_sample = 720;
    assert(iford_kws_push(s, f, x, 1440) == 1);
    assert(!iford_kws_close(s, 1) && hits == 1);
    rewind(trace);
    char line[256];
    assert(fgets(line, sizeof line, trace));
    assert(strstr(line, "Q7 3 720 1 2 ") == line);
    assert(fgetc(trace) == EOF);
    assert(!fclose(trace));
}
