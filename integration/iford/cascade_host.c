/* Offline bridge exercising the same ring and timing as the live reader. */
#include "cascade.h"
#include <math.h>
#include "pcm_ctc.h"
#ifdef IFORD_SIX_TRIAL
void six_stream(const float *scores, size_t n, unsigned char *other) {
    unsigned state=0;
    for (size_t j=0;j<n;++j) other[j]=six_other(&state,scores+6*j);
}
#endif
#ifdef IFORD_COMPETITION_TRIAL
#include "competition.h"
unsigned competition_stream(const float *features, const float *scores, size_t n, unsigned char *other) {
    competition_state s = {0};
    unsigned changed=0;
    for (size_t j=0; j<n; ++j) {
        other[j]=competition_step(&s,features+32*j,scores+5*j);
        changed+=other[j];
    }
    return changed;
}
#endif

typedef int (*verify_fn)(const int16_t *, size_t, unsigned, unsigned char *, float *);
typedef int (*tail_fn)(const int16_t *, size_t, unsigned, unsigned char *, float *, unsigned *);
/* Host ablations share the live thresholds, rolling PCM and cooldown. */
int cascade_ablation_version(void) { return 1; }
enum { REQUIRE_VERIFY=1, DIRECT_ONLY=2, PERIODIC_ONLY=3 };
static int replay(const int16_t *pcm, size_t samples, const float *scores, size_t frames,
                   tail_fn tail,
                   verify_fn verify, unsigned char *hits, unsigned char *checks, int strict,
                   const float *limits, float *confidence, const unsigned char *other) {
    if (!limits || !confidence || strict<0 || strict>PERIODIC_ONLY) return -1;
    if (!pcm || !scores || (!verify && !tail) || !hits || !checks || samples < 1280 ||
        samples%640 || frames != (samples-400)/320+1) return -1;
    cascade s;
    cascade_reset(&s);
    r5_decoder decoder = {0};
    int16_t window[CASCADE_WINDOW];
    for (size_t b=0; b<samples/640; ++b) {
        unsigned char tokens[2] = {0};
        unsigned strong = 0;
        float score = 0;
        confidence[b] = 0;
        if (b && strict!=PERIODIC_ONLY) {
            for (unsigned j=0; j<2; ++j, scores+=5) {
                for (unsigned k=0; k<5; ++k) {
                    if (!isfinite(scores[k])) return -1;
                    if (scores[k] > scores[tokens[j]]) tokens[j] = k;
                }
                tokens[j] = cascade_evidence(scores, tokens[j]);
                unsigned id = r5_scored_class(&decoder, scores, limits, &score,
                                              other ? other[2*(b-1)+j] : 0);
#ifdef IFORD_ACOUSTIC_TRIAL
                acoustic_step(&s,scores,decoder.reason==R5_TIMING && decoder.proposed &&
                    limits && decoder.minimum>=limits[decoder.proposed-1] ? decoder.proposed : 0);
#endif
                if (id) strong = id;
            }
        }
        unsigned mask = cascade_push(&s, pcm+640*b, tokens, b ? 2 : 0);
        if (strict==DIRECT_ONLY) mask = 0;
        if (strict==PERIODIC_ONLY) {
            /* 15 blocks = 600 ms, the verifier's 20-frame event horizon. */
            mask = ((b+1)%15==0 || b+1==samples/640) ? 3u : 0u;
        }
        hits[b] = strict==REQUIRE_VERIFY || strict==PERIODIC_ONLY ? 0 :
                  (unsigned char)cascade_direct(&s, strong);
        checks[b] = hits[b] ? 0 : (unsigned char)mask;
        if (hits[b]) { confidence[b] = score; continue; }
        if (!mask) continue;
        size_t n = cascade_copy(&s, window);
        unsigned char events[80] = {0};
        float values[80] = {0};
        unsigned prefix = 0;
        int nf = tail ? tail(window, n, mask, events, values, &prefix)
                      : verify(window, n, mask, events, values);
        if (nf < 1 || nf > 80 || (unsigned)nf != (n-720)/480+1) return -1;
        hits[b] = (unsigned char)cascade_scored(&s, mask, events, (unsigned)nf,
                                                values, limits, confidence+b);
        if (!hits[b] && strict!=PERIODIC_ONLY) cascade_retry(&s, mask, prefix);
    }
    return 0;
}

int cascade_replay_scored(const int16_t *pcm, size_t samples, const float *scores, size_t frames,
                   verify_fn verify, unsigned char *hits, unsigned char *checks, int strict,
                   const float *limits, float *confidence) {
    return replay(pcm,samples,scores,frames,NULL,verify,hits,checks,strict,limits,confidence,NULL);
}

int cascade_replay_tail(const int16_t *pcm, size_t samples, const float *scores, size_t frames,
                   tail_fn verify, unsigned char *hits, unsigned char *checks, int strict,
                   const float *limits, float *confidence) {
    return replay(pcm,samples,scores,frames,verify,NULL,hits,checks,strict,limits,confidence,NULL);
}
#if defined(IFORD_COMPETITION_TRIAL) || defined(IFORD_SIX_TRIAL)
int cascade_replay_competition(const int16_t *pcm, size_t samples, const float *scores, size_t frames,
                   tail_fn verify, unsigned char *hits, unsigned char *checks, int strict,
                   const float *limits, float *confidence, const unsigned char *other) {
    if (!other) return -1;
    return replay(pcm,samples,scores,frames,verify,NULL,hits,checks,strict,limits,confidence,other);
}
#endif
