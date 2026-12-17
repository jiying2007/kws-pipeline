#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#ifdef IFORD_ACOUSTIC_TRIAL
#include <math.h>
#include "acoustic_weights.h"
#endif

/* One instance per stream. Input: 40 ms PCM and completed 1212 pairs.
 * Caller owns work memory. Never pass the ring to an asynchronous consumer. */
enum { CASCADE_WINDOW = 38640, CASCADE_BLOCK = 640, CASCADE_DELAY = 10 };
#if defined(IFORD_JOINT37) && !defined(IFORD_GATE38)
#define CASCADE_DEFAULTS { .60f, .70f, .60f, .50f }
#elif defined(IFORD_WORD35)
#define CASCADE_DEFAULTS { .50f, .70f, .60f, .50f }
#else
#define CASCADE_DEFAULTS { .60f, .50f, .60f, .50f }
#endif
typedef struct {
    int16_t ring[CASCADE_WINDOW];
    unsigned cursor, filled, tokens, previous, frame, at[4], mask, countdown, proposed;
    uint64_t blocks, next[3];
#ifdef IFORD_ACOUSTIC_TRIAL
    float history[48][4];
    unsigned used, pos, extra;
    uint64_t next_extra;
#endif
    unsigned retry;
    unsigned weak_at, weak_prefix, weak_xiao;
#ifdef IFORD_ORDER_TRIAL
    unsigned recent[7], sequence;
#endif
#ifdef IFORD_K2_REPEAT_TRIAL
    unsigned isolated;
#endif
#ifdef IFORD_RECALL_TRIAL
#ifndef IFORD_K2_REPEAT_TRIAL
#error Recall proposals require cancellable isolated windows
#endif
    unsigned xiao_run;
#endif
} cascade;

static inline void cascade_reset(cascade *s) { memset(s, 0, sizeof *s); }

/* A truncated three-syllable prefix gets at most one later window.
 * The second pass consumes eight more real PCM blocks (320 ms). */
static inline void cascade_retry(cascade *s, unsigned mask, unsigned prefix) {
    unsigned eligible = mask & prefix;
    if (s->blocks && !s->retry && eligible && !s->mask) {
        s->mask = eligible;
        s->countdown = 8;
        s->retry = 1;
    }
}

/* A near-tied ni/hao under blank is evidence only, never a CTC onset. */
enum { CASCADE_WEAK_PREFIX = 0x80, CASCADE_WEAK_WO = 0x44 };
static inline unsigned char cascade_evidence(const float *scores, unsigned best) {
#ifdef IFORD_K2_REPEAT_TRIAL
    /* A blurred xiao -> wo boundary may collapse the first repetition. */
    if (best==4 && scores[4]-scores[3]<2.f) return CASCADE_WEAK_WO;
#endif
    if (!best && (scores[0]-scores[1] <= 1.f || scores[0]-scores[2] <= 1.f))
        return CASCADE_WEAK_PREFIX;
    return (unsigned char)best;
}

#ifdef IFORD_ORDER_TRIAL
/* Match an ordered four-syllable path through up to three extra onsets.
 * Always require the current wo and bound every transition (20 ms units). */
static inline unsigned ordered_proposal(cascade *s, unsigned token, unsigned frame) {
    for (unsigned j=6; j; --j) s->recent[j] = s->recent[j-1];
    s->recent[0] = frame;
    s->sequence = ((s->sequence<<4) | token) & 0xfffffff;
    /* Require an intact xiao-wo ending. Extra onsets are allowed only
     * before that pair. Short bursts are left to the original gates. */
    if ((s->sequence & 255) != 0x34 || frame-s->recent[1]<4) return 0;
    unsigned mask=0;
    for (unsigned word=1; word<=2; ++word) {
        unsigned expected = word==1 ? 0x123 : 0x343;
        unsigned end = frame;
        for (unsigned j=1; j<7; ++j) {
            unsigned at = s->recent[j];
            if (frame-at>75 || end-at>30) break;
            if (end-at<4 || ((s->sequence>>(4*j))&15)!=(expected&15)) continue;
            end = at;
            expected >>= 4;
            if (!expected) {
                if (j>3 && frame-at>=30) mask |= word;
                break;
            }
        }
    }
    return mask;
}
#endif

/* Partial paths only propose verification. They never emit hits. */
static inline unsigned cascade_token(cascade *s, unsigned token) {
    unsigned frame = s->frame++;
#ifdef IFORD_RECALL_TRIAL
    if (token==3)
        s->xiao_run = s->previous==3 ? s->xiao_run+1 : 1;
#endif
#ifdef IFORD_K2_REPEAT_TRIAL
    int weak_wo = token==CASCADE_WEAK_WO;
    if (weak_wo) token = 4;
#endif
    if (token == CASCADE_WEAK_PREFIX) {
        s->weak_at = frame;
        s->weak_prefix = 1;
        token = 0;
    }
    if (frame-s->weak_at > 45) s->weak_prefix = 0;
    unsigned old = s->previous;
    s->previous = token;
    if (!token || token == old) return 0;
    s->tokens = ((s->tokens << 4) | token) & 0xffff;
#ifdef IFORD_K2_REPEAT_TRIAL
    /* A new onset supersedes a speculative isolated pair. Do not advance
     * or merge the deadline of a later, stronger three-syllable path. */
    if (s->isolated) {
        s->isolated = 0;
        s->mask = s->countdown = 0;
    }
#endif
    for (unsigned i=0; i<3; ++i) s->at[i] = s->at[i+1];
    s->at[3] = frame;
#ifdef IFORD_ORDER_TRIAL
    unsigned ordered = ordered_proposal(s,token,frame);
    if (ordered && (s->tokens&0xfff)==0x134 &&
        s->at[2]-s->at[1]<8 && s->tokens!=0x2134 && !s->mask)
        return ordered;
#endif
    if (token == 3) {
        unsigned age = frame-s->weak_at;
        /* Do not shadow a live 234, 334 or 434 verification path. */
        s->weak_xiao = s->weak_prefix && age >= 4 &&
                       (!(s->tokens & 0xf0) || frame-s->at[2] > 75);
    }
    if (s->weak_xiao && (s->tokens & 0xff)==0x34 &&
        frame-s->at[2] >= 4 && frame-s->at[2] <= 25) return 1;
#ifdef IFORD_K2_REPEAT_TRIAL
#ifdef IFORD_RECALL_TRIAL
    /* A long xiao may absorb the middle of a fast repeat. Ask the
     * verifier once, without creating a synthetic CTC emission. */
    if (s->xiao_run>=6 && frame-s->at[2]>=12) weak_wo=1;
#endif
    if (weak_wo && !s->mask && s->blocks>=s->next[2] && (s->tokens & 0xff)==0x34 &&
        (!(s->tokens & 0xf00) || s->at[2]-s->at[1]>75) &&
        frame-s->at[2]>=10 && frame-s->at[2]<=20) {
        s->isolated = 1;
        return 2;
    }
#endif
    if (frame - s->at[1] > 75) return 0;
    switch (s->tokens & 0xfff) {
#ifdef IFORD_ROUTE_TRIAL
    /* A short hao-xiao-hao split can hide the expected 234 suffix. */
    case 0x324:
        return s->tokens==0x2324 && frame-s->at[0]<=25 &&
               s->at[2]-s->at[1]<=4 && frame-s->at[2]<=4;
    case 0x344:
        return s->at[2]-s->at[1]>=4 && frame-s->at[2]>=10 && frame-s->at[2]<=30 ? 2 : 0;
#endif
    /* Each token step is 20 ms. Allow an omitted interior syllable only
     * when the two surrounding onsets leave room for it. Full sequences
     * keep the original timing gate, including low-confidence paths. */
    case 0x124: return frame - s->at[2] >= 8;
    case 0x134: return s->at[2] - s->at[1] >= 8 ||
                       (s->tokens == 0x2134 && frame-s->at[0] <= 75);
    /* A repeated hao, or a displaced initial wo, can hide xiao.
     * These proposals only enable a full K1 match in the verifier. */
    case 0x224: return s->tokens == 0x1224 && frame-s->at[0] <= 75 &&
                       frame-s->at[1] >= 8;
    case 0x424: return s->at[2]-s->at[1] >= 8 && frame-s->at[2] >= 8;
    case 0x234:
        /* A short 4 -> 2 transition can split the first wo in 3434.
         * Keep the existing 234 timing gate and require full verification. */
        if (s->tokens == 0x1234) return 1;
        if (s->at[2] - s->at[1] < 2) return 0;
#ifdef IFORD_RECALL_TRIAL
        /* The middle vowel can compete with hao in a repeated pair. */
        if (s->tokens==0x3234 && frame-s->at[0]<=75 &&
            s->at[1]-s->at[0]>=4 && frame-s->at[2]>=4) return 3;
#endif
        return s->tokens == 0x4234 && s->at[1]-s->at[0] < 5 &&
               frame-s->at[0] <= 75 ? 3 : 1;
    /* A repeated third onset can obscure the first word's 234 suffix.
     * Permit either complete FSMN word, never a direct partial hit. */
    case 0x334: case 0x434:
        /* Repeated 4 or 3 onsets can hide the prefix. Do not change a
         * complete 3434 path or accept a partial word without the FSMN. */
        return (s->tokens == 0x2334 || s->tokens == 0x4434 || s->tokens == 0x4334)
               && frame-s->at[0] <= 75 ? 3 : 2;
    default: return 0;
    }
}

#ifdef IFORD_ACOUSTIC_TRIAL
/* Same 12 bins and 4 relative logits as iford_acoustic.pool. Only a
 * proposal: no inferred syllables enter the direct decoder. */
static inline void acoustic_step(cascade *s, const float *row, unsigned timing) {
    s->extra |= timing;
    float top=row[0];
    for (unsigned k=1;k<=4;++k) if (row[k]>top) top=row[k];
    for (unsigned k=0;k<4;++k)
        s->history[s->pos][k]=fmaxf(-1.f,(row[k+1]-top)*.125f);
    s->pos=(s->pos+1)%48;
    if (s->used<48) ++s->used;
    if (s->used<12 || row[4]<top-1.f || s->blocks<s->next_extra) return;
    float input[48], output[3];
    for (unsigned i=0;i<48;++i) input[i]=-1.f;
    for (unsigned i=48-s->used;i<48;++i) {
        const float *v=s->history[(s->pos+i)%48];
        for (unsigned j=0;j<4;++j) {
            unsigned index=(i/4)*4+j;
            if (v[j]>input[index]) input[index]=v[j];
        }
    }
    memcpy(output,acoustic_final_b,sizeof output);
    for (unsigned h=0;h<24;++h) {
        float v=acoustic_first_b[h];
        for (unsigned i=0;i<48;++i) v+=input[i]*acoustic_first_w[48*h+i];
        if (v>0) for (unsigned k=0;k<3;++k) output[k]+=v*acoustic_final_w[24*k+h];
    }
    unsigned id=output[1]>output[2] ? 1 : 2;
    if (output[id]>output[0]+1.f) s->extra |= id;
}
#endif

/* Returns a verification mask, or zero while collecting real trailing audio. */
static inline unsigned cascade_push(cascade *s, const int16_t *pcm,
                                    const unsigned char *tokens, unsigned count) {
    unsigned n = CASCADE_WINDOW-s->cursor;
    if (n > CASCADE_BLOCK) n = CASCADE_BLOCK;
    memcpy(s->ring+s->cursor, pcm, n*sizeof(*pcm));
    memcpy(s->ring, pcm+n, (CASCADE_BLOCK-n)*sizeof(*pcm));
    s->cursor = (s->cursor+CASCADE_BLOCK)%CASCADE_WINDOW;
    if (s->filled < CASCADE_WINDOW) {
        s->filled += CASCADE_BLOCK;
        if (s->filled > CASCADE_WINDOW) s->filled = CASCADE_WINDOW;
    }
    ++s->blocks;
    s->proposed = 0;
    int due = s->countdown && !--s->countdown;
#ifdef IFORD_K2_REPEAT_TRIAL
    if (due) s->isolated = 0;
#endif
    for (unsigned i=0; i<count; ++i) {
        unsigned id = cascade_token(s, tokens[i]);
        if (s->blocks < s->next[1]) id &= ~1u;
        if (s->blocks < s->next[2]) id &= ~2u;
        if (id) {
            s->proposed |= id;
            /* If the penultimate syllable is missing, allow two more blocks. */
            if (!s->mask) {
                s->retry = 0;
                s->countdown = CASCADE_DELAY + ((s->tokens & 0xfff) == 0x124 ? 2 : 0);
            }
            s->mask |= id;
        }
    }
#ifdef IFORD_ACOUSTIC_TRIAL
    unsigned extra=s->extra;
    s->extra=0;
    for (unsigned k=1;k<=2;++k) if (s->blocks<s->next[k]) extra &= ~k;
    if (extra && !s->mask && !due && s->blocks>=s->next_extra) {
        s->proposed=s->mask=extra;
        s->retry=0;
        s->countdown=CASCADE_DELAY;
        s->next_extra=s->blocks+20;
    }
#endif
    if (!due) return 0;
    unsigned mask = s->mask;
    s->mask = 0;
    return mask;
}

static inline size_t cascade_copy(const cascade *s, int16_t *out) {
    unsigned start = s->filled == CASCADE_WINDOW ? s->cursor : 0;
    unsigned n = s->filled - start;
    memcpy(out, s->ring+start, n*sizeof(*out));
    memcpy(out+n, s->ring, start*sizeof(*out));
    return s->filled;
}

/* A complete strong path supersedes any overlapping partial proposal. */
static inline unsigned cascade_direct(cascade *s, unsigned id) {
    if (!id || id > 2 || s->blocks < s->next[id]) return 0;
    s->mask = s->countdown = s->retry = 0;
#ifdef IFORD_K2_REPEAT_TRIAL
    s->isolated = 0;
#endif
    s->next[id] = s->blocks + 25;
    return id;
}

/* Prefer a matching, recent FSMN event. */
static inline unsigned cascade_scored(cascade *s, unsigned mask,
        const unsigned char *events, unsigned frames, const float *scores,
        const float *limits, float *accepted) {
    for (unsigned i=frames; i>0 && frames-i<20; --i) {
        unsigned id = events[i-1];
        if ((id == 1 || id == 2) && (mask & id) && s->blocks >= s->next[id]) {
            if (scores && !(scores[i-1] >= limits[id+1] && scores[i-1] <= 1.f)) continue;
            if (accepted) *accepted = scores[i-1];
            s->next[id] = s->blocks + 25;
            return id;
        }
    }
#ifdef IFORD_ROUTE_TRIAL
    /* An ambiguous prefix can route a complete word to the wrong slot.
     * Only reconsider an already computed, very strong full-word score. */
    if (scores && (mask==1 || mask==2)) {
        unsigned other = 3-mask;
        for (unsigned i=frames; i>0 && frames-i<20; --i) {
            float value = scores[i-1];
            if (events[i-1]!=other || s->blocks<s->next[other] ||
                !(value>=.95f && value>=limits[other+1] && value<=1.f)) continue;
            if (accepted) *accepted = value;
            s->next[other] = s->blocks+25;
            return other;
        }
    }
#endif
    return 0;
}

static inline unsigned cascade_confirm(cascade *s, unsigned mask,
                                        const unsigned char *events, unsigned frames) {
    return cascade_scored(s, mask, events, frames, NULL, NULL, NULL);
}
