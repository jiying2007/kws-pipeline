#ifndef IFORD_PCM_CTC_H
#define IFORD_PCM_CTC_H
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "frontend.h"

/* R4 fixed vocabulary. Per-stream frame numbering starts at zero. */
typedef struct {
    unsigned frame, previous, tokens, at[4], next[3];
    float confidence[4], sustained[4];
    unsigned proposed, reason;
#ifdef IFORD_K2_RISK_TRIAL
    unsigned competing, split_xiao;
#endif
    float minimum;
} r5_decoder;
enum { R5_NONE, R5_LOW, R5_TIMING, R5_COOLDOWN };

#ifdef IFORD_BURST_TRIAL
#ifndef IFORD_SIX_TRIAL
#error Burst ablation requires the six-class model
#endif
#define R5_BURST_LIMIT .70f
#else
#define R5_BURST_LIMIT .75f
#endif

#ifdef IFORD_WORD_TRIAL
#if !defined(IFORD_SIX_TRIAL) || defined(IFORD_BURST_TRIAL)
#error Word scoring requires the six-class model and the original burst limit
#endif
/* A complete repeat supplies two observations of each syllable. Penalize
 * disagreement and unequal xiao-to-wo spacing. Keep the configured per-token
 * floor independent of this pooled score. No frame-level cost. */
static inline float r5_repeat_score(const r5_decoder *d, float low) {
    const float *p = d->confidence;
    if (low <= 0.f) return 0.f;
    float x = .5f*(p[0]+p[2]) - .25f*fabsf(p[0]-p[2]);
    float w = .5f*(p[1]+p[3]) - .25f*fabsf(p[1]-p[3]);
    float a = (float)(d->at[1]-d->at[0]);
    float b = (float)(d->at[3]-d->at[2]);
    float rhythm = (1.f+fminf(a,b))/(1.f+fmaxf(a,b));
    return fmaxf(low, sqrtf(x*w)*rhythm);
}
#endif

#ifdef IFORD_SIX_TRIAL
/* Keep the original five scores for proposal timing. The NPU owns the
 * competing class. Preserve its onset decision for one CTC emission. */
static inline unsigned six_other(unsigned *state, const float *row) {
    for (unsigned k=0;k<4;++k) if (row[4]<=row[k]) {
        *state=0;
        return 0;
    }
    if (!*state) *state=row[5]>row[4] ? 2u : 1u;
    return *state==2;
}
#endif

/* A compressed ni followed by two slower transitions can score highly
 * on near words. Route to FSMN only when hao to wo spans >= 480 ms. */
static inline int r5_uneven_k1(const r5_decoder *d) {
    unsigned first = d->at[1] - d->at[0];
    return d->at[3]-d->at[1] >= 24 &&
           2*(d->at[2]-d->at[1]) >= 3*first &&
           2*(d->at[3]-d->at[2]) >= 3*first;
}

static inline unsigned r5_scored_class(r5_decoder *d, const float logits[5],
                                     const float *limits, float *score, int other) {
    unsigned best = 0, t = d->frame++;
    d->proposed = d->reason = 0;
    for (unsigned i = 1; i < 5; i++) if (logits[i] > logits[best]) best = i;
    unsigned prev = d->previous;
    d->previous = best;
    if (!best) return 0;
    /* For an uninterrupted xiao, sample the third frame once. Preserve
     * the onset time and only use this evidence for the first xiao of K2. */
    if (prev == best) {
        if (limits && best == 3 && t-d->at[3] == 2 && d->confidence[3] >= .5f &&
                d->confidence[3] < limits[1]) {
            float total = 0;
            for (unsigned i=0; i<5; ++i) total += expf(logits[i]-logits[best]);
            if (total <= 1.f/.9f) d->sustained[3] = (d->confidence[3]+1.f/total)*.5f;
        }
        return 0;
    }
    float sum = 0;
#ifdef IFORD_K2_RISK_TRIAL
    /* Remember an intervening ni/hao between two very close xiao onsets. */
    d->competing = ((d->competing << 1) |
        (best == 3 && (d->tokens & 0xf0) == 0x30 &&
         ((d->tokens & 15) == 1 || (d->tokens & 15) == 2) && t-d->at[2] <= 3)) & 15;
    /* A repeated xiao after a blank may have split a long first onset. */
    d->split_xiao = ((d->split_xiao << 1) |
        (best == 3 && (d->tokens & 15) == 3 && t-d->at[3] <= 20)) & 15;
#endif
    for (unsigned i = 0; i < 5; i++) sum += expf(logits[i] - logits[best]);
    d->tokens = ((d->tokens << 4) | best) & 0xffff;
    for (unsigned i = 0; i < 3; i++) {
        d->at[i] = d->at[i+1];
        d->confidence[i] = d->confidence[i+1];
        d->sustained[i] = d->sustained[i+1];
    }
    d->at[3] = t;
    /* Keep the original timing for FSMN proposals. A competing class
     * cannot count as direct acoustic support for the target syllable. */
    d->confidence[3] = other ? 0.f : 1.f/sum;
    d->sustained[3] = 0;
    unsigned id = d->tokens == 0x1234 ? 1 : d->tokens == 0x3434 ? 2 : 0;
    if (!id) return 0;
    d->proposed = id;
    float low = d->confidence[0];
    if (limits && id == 2 && d->sustained[0] > low) low = d->sustained[0];
    for (unsigned i=1; i<4; ++i)
        if (d->confidence[i] < low) low = d->confidence[i];
    d->minimum = low;
    float burst = low;
#ifdef IFORD_WORD_TRIAL
    if (limits && id==2 && d->at[2]-d->at[0]<5 && low>=limits[1])
        burst = r5_repeat_score(d,low);
#endif
    if (t < d->next[id]) d->reason = R5_COOLDOWN;
#ifdef IFORD_K2_RISK_TRIAL
#ifdef IFORD_K2_ONSET_TRIAL
    /* A competing ni/hao splits xiao, followed by an unusually late
     * first wo. Let the existing 434 proposal verify the entire word. */
    else if (limits && id==2 && (d->competing & 8) &&
             d->at[1]-d->at[0]>=14 && t-d->at[0]>=30)
        d->reason = R5_TIMING;
#endif
    else if (limits && id == 2 &&
             ((t-d->at[0] <= 8 && d->at[2]-d->at[1] == 1 && !(d->split_xiao & 8) &&
               !d->sustained[0]) ||
              ((d->competing & 8) && d->at[2]-d->at[1] >= 12)))
        d->reason = R5_TIMING;
#endif
#ifdef IFORD_K2_REPEAT_TRIAL
    else if (limits && id==2 &&
             ((d->at[1]-d->at[0]<=2 && t-d->at[2]>=9) ||
              (d->at[1]-d->at[0]<5 && t-d->at[2]<5 && d->at[2]-d->at[1]>12)))
        d->reason = R5_TIMING;
#endif
    else if (t-d->at[0] >= 150 || (limits && ((id == 1 && (t-d->at[2] < 3 || r5_uneven_k1(d))) ||
             /* Verify weak K2 bursts when three onsets fit in under 100 ms.
              * A single short transition also occurs in clear, fast speech. */
             (id == 2 && (t-d->at[0] < 5 ||
                          (d->at[2]-d->at[0] < 5 && burst < R5_BURST_LIMIT)))))) d->reason = R5_TIMING;
    else if (low < (limits ? limits[id-1] : .5f)) d->reason = R5_LOW;
    if (d->reason) return 0;
    if (score) *score = burst;
    d->next[id] = t + 50;
    return id;
}

static inline unsigned r5_scored(r5_decoder *d, const float logits[5],
                                 const float *limits, float *score) {
    return r5_scored_class(d,logits,limits,score,0);
}

static inline unsigned r5_accept(r5_decoder *d, const float logits[5]) {
    return r5_scored(d, logits, NULL, NULL);
}

typedef struct {
    kws_frontend_t frontend;
    float block[64];
    unsigned pending;
    r5_decoder decoder;
} r5_pcm;

static inline void r5_reset(r5_pcm *pcm) {
    const kws_model_t model = {.frame_length_samples=400, .frame_hop_samples=320,
        .feature_dim=32, .frontend_kind=KWS_FRONTEND_LOGMEL};
    memset(pcm, 0, sizeof *pcm);
    kws_frontend_init(&pcm->frontend, &model);
}

/* Caller consumes a full block before offering another sample. */
static inline int r5_push(r5_pcm *pcm, int16_t sample) {
    if (pcm->pending >= 2) return -1;
    pcm->pending += kws_frontend_push(&pcm->frontend, sample, pcm->block + 32*pcm->pending);
    return pcm->pending == 2;
}
#endif
