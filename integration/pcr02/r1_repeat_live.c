/* Single-session research executable. Classifier observations never emit hits. */
#include "pcr02_wake.h"
#include "r1_repeat_study.c"
#include <float.h>
#include <inttypes.h>

typedef struct {
    Study fft;
    real pending[STEPS * BANDS];
    double pending_norm, margin;
#ifdef PCR02_REPEAT_PACED
    double last_score, last_margin;
#endif
    uint64_t frame, cursor, limit, previous, first, wo, target;
    const unsigned char *input;
    unsigned last, peak, saved, hits, scored, expired, cancelled, overlaps, unavailable;
} Observer;

static Observer obs;

static void reset_session(pcr02_wake *w) {
    if (w) pcr02_reset(w);
    memset(&obs, 0, sizeof(obs));
}

static int advance(uint64_t end) {
    if (end < obs.cursor || end > obs.limit) return -1;
    while (obs.cursor < end) {
        unsigned n = WINDOW - obs.fft.next;
        if (n > end - obs.cursor) n = (unsigned)(end - obs.cursor);
        memcpy(obs.fft.ring + obs.fft.next, obs.input, n * sizeof(int16_t));
        obs.input += n * sizeof(int16_t);
        obs.cursor += n;
        obs.fft.next = (obs.fft.next + n) % WINDOW;
    }
    return 0;
}

static void exchange(void) {
    for (int i = 0; i < STEPS * BANDS; ++i) {
        real tmp = obs.pending[i];
        obs.pending[i] = obs.fft.saved[i];
        obs.fft.saved[i] = tmp;
    }
    double tmp = obs.pending_norm;
    obs.pending_norm = obs.fft.norm;
    obs.fft.norm = tmp;
}

static int classify(unsigned label, double margin) {
    uint64_t n = obs.frame++;
    if (obs.target && n + 2 >= obs.target) {
        if (margin > obs.margin) obs.margin = margin;
        if (n == obs.target + 2) {
            double score = 0;
            exchange();
            int rc = extract(&obs.fft, 1, &score);
            exchange();
            if (rc) ++obs.unavailable;
            else {
#ifndef PCR02_REPEAT_PACED
                printf("PAIR %" PRIu64 " %.17g %.17g\n", obs.target, score, obs.margin);
#else
                obs.last_score = score;
                obs.last_margin = obs.margin;
#endif
                ++obs.scored;
            }
            obs.target = 0;
        }
    }
    if (obs.wo && n - obs.wo > 36) {
        ++obs.expired;
        obs.wo = 0;
    }
    if (label && label != obs.last) {
        if (obs.wo) {
            if (label == 3 && n - obs.wo >= 23) {
                if (obs.target) return -1;
                obs.target = n + obs.wo - obs.first;
                obs.margin = -DBL_MAX;
                exchange();
            } else ++obs.cancelled;
            obs.wo = 0;
        }
        if (label == 4 && obs.peak == 3 && n - obs.previous >= 9 &&
            n - obs.previous <= 16 && n >= 17) {
            obs.first = obs.previous;
            obs.wo = n;
        }
        obs.peak = label;
        obs.previous = n;
    }
    obs.last = label;
    if (obs.wo && n == obs.wo + 2) {
        if (obs.target) ++obs.overlaps;
        if (extract(&obs.fft, 0, NULL)) {
            ++obs.unavailable;
            obs.wo = 0;
        } else ++obs.saved;
    }
    return 0;
}

int repeat_observe(const double *y) {
    if (advance(720 + 480 * obs.frame)) return -1;
    unsigned best = 0;
    double other = -DBL_MAX;
    for (unsigned i = 0; i < 6; ++i) {
        if (!isfinite(y[i])) return -1;
        if (y[i] > y[best]) best = i;
        if (i != 4 && y[i] > other) other = y[i];
    }
    return classify(best, y[4] - other);
}

#ifdef PCR02_REPEAT_PACED
/* One worker owns all observation state. No logging inside the measured feed. */
#ifdef PCR02_REPEAT_COST
unsigned repeat_extractions(void) {
    return obs.saved + obs.scored + obs.unavailable;
}
#endif

void repeat_paced_reset(void) {
    init_tables();
    reset_session(NULL);
}

int repeat_paced_feed(pcr02_wake *w, const void *pcm, size_t bytes) {
    obs.input = pcm;
    obs.limit += bytes / 2;
    return pcr02_feed(w, pcm, bytes) || advance(obs.limit);
}

int repeat_paced_finish(FILE *out) {
    fprintf(out, "repeat samples=%" PRIu64 " frames=%" PRIu64
            " saved=%u scored=%u expired=%u cancelled=%u overlaps=%u unavailable=%u state=%zu"
            " last_score=%.17g last_margin=%.17g\n",
            obs.cursor, obs.frame, obs.saved, obs.scored, obs.expired,
            obs.cancelled, obs.overlaps, obs.unavailable, sizeof(obs),
            obs.last_score, obs.last_margin);
    return obs.cursor != obs.limit || obs.cursor < 720 || (obs.cursor-720)/480+1 != obs.frame;
}
#else
static void hit(void *unused, const pcr02_hit *e) {
    (void)unused;
    ++obs.hits;
    printf("HIT %u %" PRIu64 "\n", (unsigned)e->keyword_id, (uint64_t)e->end_sample);
}

static int check_history(void) {
    /* Second prefix reaches its first window before the old pair finishes. */
    for (unsigned i = 0; i < WINDOW; ++i) obs.fft.ring[i] = (int16_t)i;
    for (unsigned i = 0; i < 125; ++i) {
        unsigned label = (i == 10 || i == 49 || i == 81) ? 3 :
                         (i == 26 || i == 58) ? 4 : 0;
        if (classify(label, 0)) return 1;
    }
    if (obs.scored != 2 || obs.overlaps != 1 || obs.saved != 2) return 1;
    reset_session(NULL);
    for (unsigned i = 0; i < WINDOW; ++i) obs.fft.ring[i] = (int16_t)i;
    for (unsigned i = 0; i < 100; ++i) {
        unsigned label = (i == 10 || i == 60) ? 3 :
                         (i == 19 || i == 69) ? 4 : i == 74 ? 5 : 0;
        if (classify(label, 0)) return 1;
    }
    if (obs.expired != 1 || obs.cancelled != 1 || obs.scored != 0) return 1;
    reset_session(NULL);
    for (unsigned i = 0; i < 30; ++i)
        if (classify(i == 10 ? 3 : i == 19 ? 4 : 0, 0)) return 1;
    if (obs.unavailable != 1 || obs.saved || obs.wo) return 1;
    obs.target = 5;
    reset_session(NULL);
    return obs.target || obs.frame || obs.unavailable;
}

int main(int argc, char **argv) {
    init_tables();
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return check_history();
    unsigned block = 640;
    if (argc == 2 && !strcmp(argv[1], "--odd")) block = 317;
    else if (argc != 1) return 2;
    pcr02_wake *w = pcr02_open(hit, NULL);
    if (!w) return 3;
    reset_session(w);
    int16_t pcm[640];
    int rc = 0;
    for (;;) {
        size_t bytes = fread(pcm, 1, block * 2, stdin);
        if (!bytes) break;
        obs.input = (const unsigned char *)pcm;
        obs.limit += bytes / 2;
        if (bytes % 2 || pcr02_feed(w, pcm, bytes) || advance(obs.limit)) {
            rc = 4;
            break;
        }
    }
    if (ferror(stdin) || obs.cursor < 720 || (obs.cursor-720)/480+1 != obs.frame) rc = 5;
    printf("STATS %" PRIu64 " %" PRIu64 " %u %u %u %u %u %u %u %zu\n",
           obs.cursor, obs.frame, obs.hits, obs.saved, obs.scored, obs.expired,
           obs.cancelled, obs.overlaps, obs.unavailable, sizeof(obs));
    pcr02_close(w);
    return rc;
}
#endif
