/* R1 fixed-window frontend and decoder. Full reference is host only. */
#include "r1d_pcm.h"
#include "r1d_stream.h"
#include "reference64_fbank.h"
#include "fsmn_detector.h"
#include <math.h>
#include <string.h>
#include "window_bank.h"
#ifdef IFORD_SEQUENCE_TRIAL
#include "acoustic_weights.h"
#endif

enum { frames = 80, features = 400, classes = 2601, samples = 38640 };
typedef struct { unsigned n; float *dst; } window;

static int context(void *user, int event, uint64_t index, uint64_t center,
                   uint64_t end, int eof, const double *row) {
    window *w = user;
    if (event == R1DCF_EVENT_FBANK) return 0;
    if (event != R1DCF_EVENT_CONTEXT || eof || index != w->n || index >= frames ||
        center != index*3 || end != 720+480*index) return 1;
    for (unsigned i = 0; i < features; ++i) w->dst[index*features+i] = (float)row[i];
    ++w->n;
    return 0;
}

int window_features(const unsigned char *pcm, size_t bytes, const double *table, float *dst) {
    if (!pcm || !table || !dst || bytes < 1440 || bytes > samples*2 || bytes%2) return -1;
    r1d_fbank_tables tables = {R1DCF_TABLE_SCHEMA, 400, 80*257, table, table+400};
    window_bank bank;
    r1d_pcm stream;
    window w = {0, dst};
    size_t consumed;
    if (r1d_fbank_fbank_init(&bank.bank, &tables)) return -1;
    find_spans(&bank);
    if (r1d_pcm_init(&stream, sparse_frame, &bank, context, &w) ||
        r1d_pcm_feed(&stream, pcm, bytes, &consumed) || consumed != bytes) return -1;
    return (int)w.n;
}

#ifdef IFORD_RESEARCH_CASCADE
/* Serialized by the shared channel lock. The stream owns its tables and
 * context until the final chunk, never an IPU tensor across worker calls. */
int window_chunk(const int16_t *pcm, size_t count, const double *table, int first, float *dst) {
    static r1d_fbank_tables tables;
    static window_bank bank;
    static r1d_pcm stream;
    static float rows[frames*features];
    static window w;
    size_t consumed;
    if (first) {
        tables = (r1d_fbank_tables){R1DCF_TABLE_SCHEMA,400,80*257,table,table+400};
        w = (window){0, rows};
        if (r1d_fbank_fbank_init(&bank.bank, &tables)) return -1;
        find_spans(&bank);
        if (r1d_pcm_init(&stream, sparse_frame, &bank, context, &w)) return -1;
    }
    if (r1d_pcm_feed(&stream, (const unsigned char *)pcm, count*2, &consumed) ||
        consumed != count*2) return -1;
    if (dst) memcpy(dst, rows, w.n*features*sizeof(float));
    return (int)w.n;
}
#else
static int collect(void *user, uint64_t index, uint64_t end, uint64_t delivery,
                   const double *x, const double *y) {
    (void)x; (void)delivery;
    if (index >= frames || end != 720+480*index) return 1;
    memcpy((double *)user+index*classes, y, classes*sizeof(double));
    return 0;
}

int window_reference(const unsigned char *model, size_t size, const unsigned char *tables,
                     const unsigned char *pcm, size_t bytes, double *logits) {
    if (!logits || !pcm || bytes > samples*2) return -1;
    r1d_stream *s = r1d_create(model, size, tables, 20960*4, collect, logits);
    if (!s) return -1;
    size_t consumed;
    int n = r1d_feed(s, pcm, bytes, &consumed) || consumed != bytes ? -1 : (int)r1d_frames(s);
    r1d_destroy(s);
    return n;
}

#endif

/* Only retry a failed scored window. Replay token IDs, never the IPU.
 * A single weak, unrelated frame between target onsets can be CTC blank.
 * Strong competitors, repeated intrusions and missing syllables stay rejected. */
static int recover_insertion(const uint16_t *tokens, const float *margin, unsigned n,
                             unsigned char *events, float *scores) {
    for (unsigned skip=1; skip+1<n; ++skip) {
        unsigned t = tokens[skip];
        int duplicate = 0;
#ifdef IFORD_WINDOW_TRIAL
        duplicate = t==2093 && !tokens[skip-1] &&
                    (skip>=2 && (tokens[skip-2]==t ||
                     (skip>=3 && !tokens[skip-2] && tokens[skip-3]==t)));
#endif
        if (!t || t==1027 || t==1401 || t==1462 || (t==2093 && !duplicate) ||
            t==tokens[skip-1] || t==tokens[skip+1] || (!duplicate && margin[skip]>=2.f)) continue;
        fsmn_detector d;
        fsmn_detector_init(&d);
        for (unsigned i=0; i<n; ++i) {
            int id = fsmn_detector_step(&d, i, i==skip ? 0 : tokens[i]);
            if (id < 0) return -1;
            if (!id || i <= skip || d.token_frames[0] >= skip) continue;
            if (duplicate && (id!=2 || skip<=d.token_frames[1] || skip>=d.token_frames[2])) continue;
            float low = margin[i];
#ifdef IFORD_WO_HEAD_TRIAL
            /* The adapted filter can lead by one frame. Require two strong
             * continuations and keep the original onset and other checks. */
            if (id==2 && low>0 && low<1.f && i+2<n && tokens[i]==2093 &&
                tokens[i+1]==2093 && tokens[i+2]==2093 &&
                margin[i+1]>=3.f && margin[i+2]>=3.f)
                low = 1.f;
#endif
            for (unsigned j=0; j<4; ++j) {
                if (j && d.token_frames[j]-d.token_frames[j-1] > 12) {
                    low = 0;
                    break;
                }
                if (d.token_frames[j]!=i) low = fminf(low, margin[d.token_frames[j]]);
            }
            if (low < 1.f) continue;
            events[i] = (unsigned char)id;
            scores[i] = 1.f/(1.f+expf(-low));
            return 0;
        }
    }
    return 0;
}

#ifdef IFORD_K2_REPEAT_TRIAL
/* When both xiao onsets are strong, permit a weak competing syllable
 * at the first wo. Never infer either xiao or the final wo. */
static float repeat_support(const fsmn_detector *d, const float *margin, unsigned length) {
    if (d->used < length) return 0;
    unsigned offset = d->used-length;
    const uint32_t *t = d->tokens+offset;
    const uint64_t *at = d->token_frames+offset;
    if (t[0]!=1462 || t[1]==1462 || t[1]==2093 || t[2]!=1462 ||
        (length==4 && t[3]!=2093)) return 0;
    for (unsigned j=1; j<length; ++j)
        if (at[j]-at[j-1]<(j==2 ? 2u : 3u) || at[j]-at[j-1]>12) return 0;
    if (margin[at[0]]<2.f || margin[at[2]]<2.f) return 0;
    return fmaxf(0, 1.5f-margin[at[1]]);
}
#endif

#if defined(IFORD_SEQUENCE_TRAIN) || defined(IFORD_SEQUENCE_TRIAL)
/* Prefix-free CTC forward sum. Restart before each frame and absorb on
 * entering the final vowel. Neither padding nor silence can repeat a hit. */
static void sequence_forward(const float *rows, unsigned n, float peak[2], unsigned at[2]) {
    static const unsigned words[2][7]={{1027,0,1401,0,1462,0,2093},
                                       {1462,0,2093,0,1462,0,2093}};
    float state[2][7]={{0}};
    peak[0]=peak[1]=0;
    for (unsigned i=0;i<n;++i,rows+=classes) {
        float top=rows[0], total=0;
        for (unsigned k=1;k<classes;++k) if (rows[k]>top) top=rows[k];
        for (unsigned k=0;k<classes;++k)
            if (rows[k]-top>=-18.f) total+=expf(rows[k]-top);
        for (unsigned k=0;k<2;++k) {
            float *s=state[k];
            for (int j=6;j>=0;--j) {
                float mass=j==0 ? 1.f : s[j-1];
                if (j!=6) mass+=s[j];
                if (j>=2 && !(j&1)) mass+=s[j-2];
                s[j]=mass*expf(rows[words[k][j]]-top)/total;
            }
            if (i+20>=n && s[6]>peak[k]) {
                peak[k]=s[6];
                at[k]=i;
            }
        }
    }
}
#ifdef IFORD_SEQUENCE_TRAIN
void sequence_features(const float *rows, unsigned n, float out[2]) {
    unsigned at[2]={0};
    sequence_forward(rows,n,out,at);
}
#endif
#endif

#ifdef IFORD_SOFT_TRIAL
#include "repeat_weights.h"
/* Mirror iford_repeat.collect. Score only the vowel between distinct
 * xiao onsets, never extrapolate from a single xiao-wo pair. */
static void weak_repeat(const float *rows, const uint16_t *tokens, const float *margin,
                        unsigned n, unsigned char *events, float *scores) {
    unsigned x[2], count=0;
    for (unsigned i=0; i<n; ++i) {
        if (tokens[i]!=1462 || (i && tokens[i-1]==1462)) continue;
        if (count==2) return;
        x[count++]=i;
    }
    if (count!=2 || x[1]-x[0]<7 || x[1]-x[0]>24) return;
    unsigned end=x[1]+2;
    while (end<n && tokens[end]!=2093) ++end;
    if (end>=n || end-x[1]>12) return;
    for (unsigned i=x[0]; i<end; ++i) {
        /* Leave emitted vowels to the existing insertion checks. */
        if (i<x[1] && tokens[i]==2093) return;
        if (tokens[i] && tokens[i]!=1462 && tokens[i]!=2093 && margin[i]>=1.5f) return;
    }
    float v[3]={0,0,-INFINITY}, best=-INFINITY;
    for (unsigned i=x[0]+2; i+1<x[1]; ++i) {
        const float *row=rows+i*classes;
        float other=row[1];
        for (unsigned k=2; k<classes; ++k)
            if (k!=2093 && row[k]>other) other=row[k];
        float gap=row[2093]-other, blank=row[2093]-row[0];
        if (gap>v[2]) v[2]=gap;
        if (fminf(gap,blank)>best) {
            best=fminf(gap,blank);
            v[0]=gap;
            v[1]=blank;
        }
    }
    float z=repeat_weights[3];
    for (unsigned i=0; i<3; ++i)
        z+=repeat_weights[i]*fmaxf(-12.f,fminf(12.f,v[i]));
    if (z>0) {
        events[end]=2;
        scores[end]=1.f/(1.f+expf(-fminf(z,margin[end])));
    }
}
#endif

int window_scored_tail(const float *logits, size_t n, unsigned char *events, float *scores,
                       unsigned *prefix) {
    if (prefix) *prefix = 0;
    if (!logits || !events || !n || n > frames) return -1;
    fsmn_detector d;
    fsmn_detector_init(&d);
    float margin[frames];
    uint16_t tokens[frames];
    int matched = 0;
    for (unsigned i=0; i<n; ++i, logits+=classes) {
        unsigned best = 0;
        float runner = -INFINITY;
        for (unsigned k=0; k<classes; ++k) {
            if (!isfinite(logits[k])) return -1;
            if (k && logits[k] > logits[best]) {
                runner = logits[best];
                best = k;
            } else if (k && logits[k] > runner) runner = logits[k];
        }
        margin[i] = logits[best] - runner;
#ifdef IFORD_WINDOW_TRIAL
        /* A weak onset may lead a sustained peak by one 30 ms frame.
         * Preserve onset indices, and leave unscored reference decoding alone. */
        if (scores && (best==1462 || best==2093) && i+1<n && margin[i]>0 && margin[i]<.41f) {
            const float *next = logits+classes;
            float second = -INFINITY;
            for (unsigned k=0; k<classes; ++k)
                if (k!=best && next[k]>second) second=next[k];
            if (next[best]-second>=3.f) margin[i]=(margin[i]+1.f)*.5f;
        }
#endif
        tokens[i] = (uint16_t)best;
        int id = fsmn_detector_step(&d, i, best);
        if (id < 0) return -1;
#ifdef IFORD_WO_HEAD_TRIAL
        /* A weak, isolated final wo should not complete a second weak
         * onset in K1. A sustained wo or three solid onsets suffice. */
        if (scores && id==1 && margin[i]<1.f && i+1<n) {
            const float *next = logits+classes;
            unsigned k=0;
            while (k<classes && (k==best || next[k]<next[best])) ++k;
            if (k<classes) {
                for (unsigned j=0; j<3; ++j)
                    if (margin[d.token_frames[j]]<2.f) id=0;
            }
        }
#endif
        events[i] = (unsigned char)id;
        matched |= id;
        if (scores) {
            scores[i] = 0;
            if (id) {
                float low = margin[i];
                for (unsigned j=0; j<4; ++j)
                    low = fminf(low, margin[d.token_frames[j]]);
                scores[i] = 1.f/(1.f+expf(-low));
            }
        }
    }
    if (matched || !scores) return 0;
    if (recover_insertion(tokens, margin, (unsigned)n, events, scores)) return -1;
#ifdef IFORD_K2_REPEAT_TRIAL
    for (unsigned i=0; i<n; ++i) if (events[i]) return 0;
    float support = repeat_support(&d, margin, 4);
    if (support>0) {
        unsigned end = d.token_frames[3];
        events[end] = 2;
        scores[end] = 1.f/(1.f+expf(-fminf(support,margin[end])));
        return 0;
    }
#endif
#if defined(IFORD_DIP_TRIAL) && defined(IFORD_K2_REPEAT_TRIAL)
    /* A swallowed first wo may be the runner-up to blank. Require two
     * distinct xiao onsets and a strong, sustained final wo. */
    if (d.used >= 3) {
        const uint64_t *at = d.token_frames + d.used - 3;
        const uint32_t *t = d.tokens + d.used - 3;
        unsigned a = at[0], b = at[1], c = at[2];
        if (t[0]==1462 && t[1]==1462 && t[2]==2093 &&
            b-a>=8 && b-a<=20 && c-b>=3 && c-b<=12 &&
            margin[a]>=3.f && margin[b]>=2.f && margin[c]>=3.f &&
            c+1<n && tokens[c+1]==2093 && margin[c+1]>=3.f) {
            float support = 0;
            for (unsigned j=a+3; j+3<=b; ++j) {
                if (tokens[j] || margin[j]<=0 || margin[j]>1.f) continue;
                const float *row = logits-(n-j)*classes;
                if (row[0]-row[2093]!=margin[j]) continue;
                /* Score the phonetic distinction against alternative syllables.
                 * Blank is already gated separately above. */
                float alternate = -INFINITY;
                for (unsigned k=1; k<classes; ++k)
                    if (k!=2093 && row[k]>alternate) alternate=row[k];
                support = fmaxf(support, row[2093]-alternate);
            }
            if (support>=1.f) {
                support = fminf(support, fminf(margin[a], fminf(margin[b], margin[c])));
                events[c] = 2;
                scores[c] = 1.f/(1.f+expf(-support));
                return 0;
            }
        }
    }
#endif
#ifdef IFORD_SOFT_TRIAL
    for (unsigned i=0; i<n; ++i) if (events[i]) return 0;
    weak_repeat(logits-n*classes,tokens,margin,(unsigned)n,events,scores);
    for (unsigned i=0; i<n; ++i) if (events[i]) return 0;
#endif
#ifdef IFORD_SEQUENCE_TRIAL
    /* Recover a deletion only. Do not override a competing syllable or
     * the safeguards on an already complete word. */
    for (unsigned i=0;i<n;++i) if (events[i]) return 0;
    if (d.used>=3 && d.tokens[d.used-1]==2093 && n-d.token_frames[d.used-1]<=20) {
        const uint32_t *t=d.tokens+d.used-3;
        unsigned repeat=t[0]==1462 && t[1]==1462;
        unsigned greeting=t[0]==1027 && (t[1]==1401 || t[1]==1462);
        if (!repeat && !greeting) return 0;
        float peak[2];
        unsigned at[2]={0};
        unsigned start=(unsigned)d.token_frames[d.used-3];
        sequence_forward(logits-(n-start)*classes,(unsigned)n-start,peak,at);
        unsigned k=repeat;
        if (peak[k]>peak[1-k] && start+at[k]>=d.token_frames[d.used-1]) {
            /* Development log-odds adjustment for the missing vowel. */
            float z=acoustic_scale[k]*logf(peak[k])+acoustic_bias[k]+(k ? .52f : -.35f);
            if (z>0) {
                events[start+at[k]]=(unsigned char)(k+1);
                scores[start+at[k]]=1.f/(1.f+expf(-z));
                return 0;
            }
        }
    }
#endif
    if (prefix && d.used >= 3 && n-d.token_frames[d.used-1] <= 6) {
        for (unsigned i=0; i<n; ++i) if (events[i]) return 0;
        const uint32_t *t = d.tokens+d.used-3;
        if (t[2]==1462) {
            if (t[0]==1027 && t[1]==1401) *prefix = 1;
            if (t[0]==1462 && t[1]==2093) *prefix = 2;
#ifdef IFORD_K2_REPEAT_TRIAL
            if (repeat_support(&d, margin, 3)>0) *prefix = 2;
#endif
        }
    }
    return 0;
}

int window_scored(const float *logits, size_t n, unsigned char *events, float *scores) {
    return window_scored_tail(logits, n, events, scores, NULL);
}

int window_decode(const float *logits, size_t n, unsigned char *events) {
    return window_scored(logits, n, events, NULL);
}
