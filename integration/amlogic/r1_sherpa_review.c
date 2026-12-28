#include "r1_sherpa_review.h"
#ifdef R1_ADLA_RESEARCH_K2_COMPACT
#include "r1_k2_compact.h"
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { kDim = 320, kContexts = 27, kBatch = 4, kRows = kBatch * kContexts,
       kTokens = R1_REVIEW_TOKENS_PER_PATH, kPrefixes = kTokens + 1,
       kPaths = R1_REVIEW_PRONUNCIATIONS, kFrames = R1_REVIEW_MAX_FRAMES,
       kVocab = R1_REVIEW_VOCABULARY, kFrameSamples = 640,
       kOpenRows = R1_REVIEW_BEAM_WIDTH + 1, kOpenCacheSlots = 64, kFramesPerSecond = 25 };

#ifdef R1_ADLA_RESEARCH_LAZY_PATHS
_Static_assert(kFrames % kBatch == 0, "encoder batches must fit the frame ring");
#endif

#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
enum { kMinAge = 12, kMaxAge = 44, kRepeatPath = 3 };

typedef struct {
    float score, weakest;
    uint64_t tokens[R1_REVIEW_TOKENS_PER_PATH];
} prefix;

typedef struct {
    prefix starts[kMaxAge + 1][R1_REVIEW_TOKENS_PER_PATH - 1];
} search;

typedef struct {
    prefix path;
    uint64_t start, end;
} repeat_completion;

#endif

#ifdef R1_ADLA_RESEARCH_K2_LEXICAL
enum { kLexicalGap = 5, kLexicalRing = kLexicalGap + 1 };
typedef struct {
    float total, weakest;
    uint64_t start;
} lexical_path;
#endif

typedef struct {
    int key_plus_one;
    float projected[kDim];
} r1_projection_cache_entry;

struct r1_sherpa_review {
    const SherpaOnnxKeywordSpotter *spotter;
    const SherpaOnnxOnlineStream *stream;
    uint64_t next_frame, available_sample, first;
    int failed;
#ifdef R1_ADLA_RESEARCH_K2_COMPACT
    r1_k2_compact *compact;
    uint64_t compact_packet_end;
#endif
#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
    void *shadow;
    int64_t shadow_span[2];
#endif
#ifdef R1_ADLA_RESEARCH_K2_LEXICAL
    lexical_path lexical_history[kLexicalRing][kTokens];
    uint64_t lexical_scanned, lexical_last_offer;
    int lexical_above, lexical_offered;
#ifdef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
    float alternate_first_vowel[kFrames];
    lexical_path alternate_history[kLexicalRing][kTokens];
    uint64_t alternate_last_offer;
    int alternate_above, alternate_offered;
#endif
#endif
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    search repeat_state;
    uint64_t repeat_scanned;
#endif
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
    search greeting_state;
#endif
#if defined(R1_ADLA_RESEARCH_REPEAT_MIDGAP) || defined(R1_ADLA_RESEARCH_REPEAT_SCORE_SLOPE)
    float repeat_margin;
#endif
#ifdef R1_ADLA_RESEARCH_SHERPA_K1_NEAR
    float greeting_margin;
#endif
    int64_t contexts[kContexts * 2];
    unsigned context_count, index[kPaths][kPrefixes];
    float fixed_projections[kContexts * kDim];
    r1_projection_cache_entry open_cache[kOpenCacheSlots];
    float frames[kFrames][kDim];
    uint64_t ready[kFrames];
    float encoder_input[kRows * kDim];
    float decoder_input[kRows * kDim];
    float logits[kRows * kVocab];
    /* Mirror each cache entry so an acoustic crop never needs a ring copy. */
    float held[2 * kFrames * kPaths * kPrefixes];
    float emitted[2 * kFrames * kPaths * kTokens];
#ifdef R1_ADLA_RESEARCH_LAZY_PATHS
    uint64_t cached_batch_end[kFrames / kBatch];
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    uint64_t cached_repeat_end[kFrames / kBatch];
#endif
#endif
};

int r1_sherpa_review_proposal(const SherpaOnnxKeywordResult *result,
    uint64_t available_sample, r1_sherpa_proposal *proposal)
{
    if (!result || !proposal || !result->keyword)
        return -1;
    const char *tag = result->keyword;
    if (!*tag)
        return 0;
    int sandhi = !strcmp(tag, "s1") || !strcmp(tag, "s2");
    unsigned word = !strcmp(tag, "k2") ? 2 : 1;
    if ((!sandhi && word == 1 && strcmp(tag, "k1")) || !result->timestamps || result->count != 8)
        return -1;
    double start = ((double)result->start_time + result->timestamps[0]) * kFramesPerSecond;
    double end = ((double)result->start_time + result->timestamps[result->count - 1]) * kFramesPerSecond;
    if (!isfinite(start) || !isfinite(end) || start < 0 || start >= end ||
        end > (double)(available_sample / kFrameSamples) + 0.5)
        return -1;
    uint64_t start_frame = (uint64_t)llround(start), end_frame = (uint64_t)llround(end);
    if (end_frame > available_sample / kFrameSamples || start_frame >= end_frame)
        return -1;
    *proposal = (r1_sherpa_proposal){word, sandhi, start_frame * kFrameSamples, end_frame * kFrameSamples};
    return 1;
}

static int map_contexts(r1_sherpa_review *review)
{
    for (unsigned path = 0; path < kPaths; ++path) {
        int64_t older = -1, newer = 0;
        for (unsigned i = 0; i < kPrefixes; ++i) {
            unsigned index = 0;
            while (index < review->context_count &&
                (review->contexts[index * 2] != older || review->contexts[index * 2 + 1] != newer))
                ++index;
            if (index == review->context_count) {
                if (index == kContexts)
                    return -1;
                review->contexts[index * 2] = older;
                review->contexts[index * 2 + 1] = newer;
                ++review->context_count;
            }
            review->index[path][i] = index;
            if (i < kTokens) {
                older = newer;
                newer = r1_review_pronunciations[path][i];
            }
        }
    }
    return review->context_count == kContexts ? 0 : -1;
}

r1_sherpa_review *r1_sherpa_review_create(const SherpaOnnxKeywordSpotter *spotter,
    const SherpaOnnxOnlineStream *stream)
{
    if (!spotter || !stream)
        return NULL;
    r1_sherpa_review *review = calloc(1, sizeof *review);
    if (!review)
        return NULL;
    review->spotter = spotter;
    review->stream = stream;
    if (map_contexts(review) || !SherpaOnnxRunKeywordReviewDecoder(spotter,
            review->contexts, kContexts, review->fixed_projections)) {
        free(review);
        return NULL;
    }
    return review;
}

void r1_sherpa_review_destroy(r1_sherpa_review *review)
{
#ifdef R1_ADLA_RESEARCH_K2_COMPACT
    if (review)
        r1_k2_compact_destroy(review->compact);
#endif
#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
    if (review)
        SherpaOnnxDestroyKeywordShadow(review->shadow);
#endif
    free(review);
}

#ifdef R1_ADLA_RESEARCH_K2_COMPACT
int r1_sherpa_review_enable_compact(r1_sherpa_review *review)
{
    review->compact = r1_k2_compact_create();
    return review->compact ? 0 : -1;
}

void r1_sherpa_review_compact_packet(r1_sherpa_review *review, uint64_t packet_end)
{
    review->compact_packet_end = packet_end;
}

int r1_sherpa_review_take_compact(r1_sherpa_review *review, uint64_t available,
                                  int packet_complete, r1_k2_compact_offer *offer)
{
    return review->compact ? r1_k2_compact_take(review->compact, available, packet_complete, offer) : 0;
}
#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
int r1_sherpa_review_take_greeting(r1_sherpa_review *review, uint64_t available,
                                   r1_k2_compact_offer *offer)
{
    return review->compact ? r1_k2_compact_take_greeting(review->compact, available, offer) : 0;
}
#endif
#endif

static void observe(void *opaque, int64_t first, const float *frames, int32_t count, int32_t dim)
{
    r1_sherpa_review *review = opaque;
    if (first < 0 || (uint64_t)first != review->next_frame || count != kBatch || dim != kDim) {
        review->failed = 1;
        return;
    }
#ifdef R1_ADLA_RESEARCH_K2_COMPACT
    if (review->compact &&
        r1_k2_compact_observe(review->compact, review->available_sample, review->compact_packet_end,
                              first, frames, count, dim)) {
        r1_k2_compact_destroy(review->compact);
        review->compact = NULL;
    }
#endif
    for (int32_t i = 0; i < count; ++i) {
        size_t index = review->next_frame++ % kFrames;
        memcpy(review->frames[index], frames + (size_t)i * kDim, sizeof review->frames[index]);
        review->ready[index] = review->available_sample;
    }
}

static int log_probabilities(float logits[kVocab])
{
    float max = logits[0];
    for (unsigned i = 1; i < kVocab; ++i)
        max = fmaxf(max, logits[i]);
    float sum = 0.f;
    for (unsigned i = 0; i < kVocab; ++i) {
        logits[i] -= max;
        sum += expf(logits[i]);
    }
    if (!(sum >= 1.f) || !isfinite(sum))
        return -1;
    float denom = logf(sum);
    for (unsigned i = 0; i < kVocab; ++i)
        logits[i] -= denom;
    return 0;
}

static float hold_probability(const float logits[kVocab])
{
    return fmaxf(logits[0], logits[2]) + log1pf(expf(-fabsf(logits[0] - logits[2])));
}

static void copy_embedding(r1_sherpa_review *review, unsigned row, uint64_t frame)
{
    memcpy(review->encoder_input + row * kDim, review->frames[frame % kFrames],
        sizeof review->frames[0]);
}

static int join(r1_sherpa_review *review, unsigned rows)
{
    if (!SherpaOnnxRunKeywordReviewJoiner(review->spotter, review->encoder_input,
            review->decoder_input, (int32_t)rows, review->logits))
        return -1;
    for (unsigned i = 0; i < rows; ++i)
        if (log_probabilities(review->logits + i * kVocab))
            return -1;
    return 0;
}

#ifdef R1_ADLA_RESEARCH_SHERPA_K1_WU_VETO
int r1_sherpa_review_greeting_wu_veto(r1_sherpa_review *review, uint64_t start,
    uint64_t end, uint64_t ready)
{
    enum { narrow = 1280, wide = 3840, max_rows = 2 * wide / kFrameSamples + 1,
           wo_prefix_path = 0, terminal_prefix = kTokens - 1, wu_flat = 243 };
    /* ō, ǒ, ó, ò, uō, uó, uǒ, uò in the pinned Zipformer vocabulary. */
    static const unsigned wo[] = {240, 253, 212, 209, 171, 163, 177, 162};
    _Static_assert((int)max_rows <= (int)kRows, "terminal search must fit the joiner buffers");
    if (!review || review->failed || start > end || end > ready || !review->next_frame)
        return 0;

    uint64_t first = end > wide ? end - wide : 0;
    if (first < start)
        first = start;
    const uint64_t oldest = review->next_frame > kFrames ? review->next_frame - kFrames : 0;
    if (first / kFrameSamples < oldest)
        return 0;

    const unsigned context = review->index[wo_prefix_path][terminal_prefix];
    uint64_t positions[max_rows];
    unsigned rows = 0;
    for (uint64_t frame = first / kFrameSamples; frame < review->next_frame; ++frame) {
        const uint64_t position = frame * kFrameSamples;
        if (position > end && position - end > wide)
            break;
        if (position < first || review->ready[frame % kFrames] > ready)
            continue;
        positions[rows] = position;
        copy_embedding(review, rows, frame);
        memcpy(review->decoder_input + rows * kDim, review->fixed_projections + context * kDim,
            kDim * sizeof(float));
        ++rows;
    }
    if (!rows || join(review, rows))
        return 0;

    float wide_target = -INFINITY, local_target = -INFINITY, local_rival = -INFINITY;
    for (unsigned row = 0; row < rows; ++row) {
        const float *logits = review->logits + row * kVocab;
        const float hold = hold_probability(logits);
        float target = -INFINITY;
        for (unsigned i = 0; i < sizeof wo / sizeof wo[0]; ++i)
            target = fmaxf(target, logits[wo[i]] - hold);
        wide_target = fmaxf(wide_target, target);
        const uint64_t distance = positions[row] > end ? positions[row] - end : end - positions[row];
        if (distance <= narrow) {
            local_target = fmaxf(local_target, target);
            local_rival = fmaxf(local_rival, logits[wu_flat] - hold);
        }
    }
    return isfinite(local_target) && local_rival > -1.f && local_rival - local_target > 4.f && wide_target < 0.f;
}
#endif

#ifdef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
static float alternate_first_vowel(const float *logits, float hold)
{
    static const unsigned family[] = {212, 253, 209, 171, 163, 177, 162};
    static const unsigned rivals[] = {243, 217, 256, 215};
    float best = -INFINITY, rival = -INFINITY;
    for (unsigned i = 0; i < sizeof family / sizeof family[0]; ++i)
        best = fmaxf(best, logits[family[i]]);
    for (unsigned i = 0; i < sizeof rivals / sizeof rivals[0]; ++i)
        rival = fmaxf(rival, logits[rivals[i]]);
    const float family_margin = best - hold;
    return family_margin - (rival - hold) >= 1.f ? family_margin - 1.f : -INFINITY;
}
#endif

static int cache_paths(r1_sherpa_review *review, uint64_t first)
{
    for (unsigned i = 0; i < kBatch; ++i) {
        for (unsigned c = 0; c < kContexts; ++c)
            copy_embedding(review, i * kContexts + c, first + i);
        memcpy(review->decoder_input + i * kContexts * kDim, review->fixed_projections,
            sizeof review->fixed_projections);
    }
    if (join(review, kRows))
        return -1;
    for (unsigned i = 0; i < kBatch; ++i) {
        size_t frame = (first + i) % kFrames;
        float *held = review->held + frame * kPaths * kPrefixes;
        float *emitted = review->emitted + frame * kPaths * kTokens;
        float hold[kContexts];
        for (unsigned c = 0; c < kContexts; ++c)
            hold[c] = hold_probability(review->logits + (i * kContexts + c) * kVocab);
#ifdef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
        const unsigned first_vowel = review->index[kRepeatPath][3];
        review->alternate_first_vowel[frame] = alternate_first_vowel(
            review->logits + (i * kContexts + first_vowel) * kVocab, hold[first_vowel]);
#endif
        for (unsigned path = 0; path < kPaths; ++path) {
            for (unsigned prefix = 0; prefix < kPrefixes; ++prefix) {
                unsigned c = review->index[path][prefix];
                held[path * kPrefixes + prefix] = hold[c];
                if (prefix < kTokens) {
                    unsigned token = r1_review_pronunciations[path][prefix];
                    emitted[path * kTokens + prefix] =
                        review->logits[(i * kContexts + c) * kVocab + token];
                }
            }
        }
        memcpy(held + kFrames * kPaths * kPrefixes, held, kPaths * kPrefixes * sizeof *held);
        memcpy(emitted + kFrames * kPaths * kTokens, emitted, kPaths * kTokens * sizeof *emitted);
    }
    return 0;
}

#if defined(R1_ADLA_RESEARCH_LAZY_PATHS) && defined(R1_ADLA_RESEARCH_REPEAT_REVIEW)
static int cache_split(r1_sherpa_review *review, uint64_t first, int scan)
{
    unsigned repeat_context[kContexts] = {0};
    for (unsigned p = 0; p < kPrefixes; ++p)
        repeat_context[review->index[kRepeatPath][p]] = 1;

    unsigned packed[kContexts], group_size = 0;
    for (unsigned c = 0; c < kContexts; ++c) {
        if (repeat_context[c] != (unsigned)scan)
            continue;
        packed[c] = group_size++;
    }
    for (unsigned i = 0; i < kBatch; ++i) {
        for (unsigned c = 0; c < kContexts; ++c) {
            if (repeat_context[c] != (unsigned)scan)
                continue;
            const unsigned row = i * group_size + packed[c];
            copy_embedding(review, row, first + i);
            memcpy(review->decoder_input + row * kDim, review->fixed_projections + c * kDim,
                   kDim * sizeof(float));
        }
    }
    if (join(review, kBatch * group_size))
        return -1;

    for (unsigned i = 0; i < kBatch; ++i) {
        const size_t frame = (first + i) % kFrames;
        float *held = review->held + frame * kPaths * kPrefixes;
        float *emitted = review->emitted + frame * kPaths * kTokens;
        float hold[kContexts];
        for (unsigned c = 0; c < kContexts; ++c)
            if (repeat_context[c] == (unsigned)scan)
                hold[c] = hold_probability(review->logits + (i * group_size + packed[c]) * kVocab);
#ifdef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
        if (scan) {
            const unsigned first_vowel = review->index[kRepeatPath][3];
            review->alternate_first_vowel[frame] = alternate_first_vowel(
                review->logits + (i * group_size + packed[first_vowel]) * kVocab, hold[first_vowel]);
        }
#endif
        for (unsigned path = 0; path < kPaths; ++path) {
            for (unsigned p = 0; p < kPrefixes; ++p) {
                const unsigned c = review->index[path][p];
                if (repeat_context[c] != (unsigned)scan)
                    continue;
                held[path * kPrefixes + p] = hold[c];
                if (p < kTokens)
                    emitted[path * kTokens + p] = review->logits[(i * group_size + packed[c]) * kVocab +
                        r1_review_pronunciations[path][p]];
            }
        }
        memcpy(held + kFrames * kPaths * kPrefixes, held, kPaths * kPrefixes * sizeof *held);
        memcpy(emitted + kFrames * kPaths * kTokens, emitted, kPaths * kTokens * sizeof *emitted);
    }
    return 0;
}

static int prepare_repeat_paths(r1_sherpa_review *review, uint64_t first)
{
    const size_t slot = (first % kFrames) / kBatch;
    if (review->cached_batch_end[slot] == first + kBatch || review->cached_repeat_end[slot] == first + kBatch)
        return 0;
    if (cache_split(review, first, 1)) {
        review->failed = 1;
        return -1;
    }
    review->cached_repeat_end[slot] = first + kBatch;
    return 0;
}
#endif

#ifdef R1_ADLA_RESEARCH_LAZY_PATHS
static int prepare_paths(r1_sherpa_review *review, uint64_t first, uint64_t stop)
{
    /* Preserve the original ONNX batch shape. Overlapping crops reuse the
     * fixed-path scores until that encoder batch leaves the frame ring. */
    uint64_t batch = first - first % kBatch;
    for (; batch < stop; batch += kBatch) {
        const size_t slot = (batch % kFrames) / kBatch;
        if (review->cached_batch_end[slot] == batch + kBatch)
            continue;
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
        const int error = review->cached_repeat_end[slot] == batch + kBatch ?
            cache_split(review, batch, 0) : cache_paths(review, batch);
#else
        const int error = cache_paths(review, batch);
#endif
        if (error) {
            review->failed = 1;
            return -1;
        }
        review->cached_batch_end[slot] = batch + kBatch;
    }
    return 0;
}
#endif

int r1_sherpa_review_decode(r1_sherpa_review *review, uint64_t available_sample)
{
    if (!review || review->failed || available_sample < review->available_sample)
        return -1;
    review->available_sample = available_sample;
    uint64_t before = review->next_frame;
#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
    const int decoded = SherpaOnnxDecodeKeywordStreamWithShadow(review->spotter, review->stream,
        observe, review, &review->shadow, review->shadow_span);
    if (decoded <= 0) {
        review->failed = decoded < 0;
        return decoded;
    }
#else
    if (!SherpaOnnxDecodeKeywordStreamWithObserver(review->spotter, review->stream, observe, review))
        return 0;
#endif
    int valid = !review->failed && review->next_frame - before == kBatch;
#ifndef R1_ADLA_RESEARCH_LAZY_PATHS
    valid = valid && !cache_paths(review, before);
#endif
    if (valid)
        return 1;
    review->failed = 1;
    return -1;
}

#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
int r1_sherpa_review_shadow(const r1_sherpa_review *review, r1_sherpa_proposal *proposal)
{
    if (review->shadow_span[0] < 0 || review->shadow_span[1] <= review->shadow_span[0] ||
        (uint64_t)review->shadow_span[1] > review->available_sample)
        return 0;
    *proposal = (r1_sherpa_proposal){2, 0, (uint64_t)review->shadow_span[0], (uint64_t)review->shadow_span[1]};
    return 1;
}
#endif

#ifdef R1_ADLA_RESEARCH_K2_LEXICAL
static lexical_path lexical_step(r1_sherpa_review *review, uint64_t frame
#ifdef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
    , lexical_path history[kLexicalRing][kTokens], float alternate_vowel
#endif
)
{
    static const float penalty[kLexicalGap] = {.20f, 0.f, .20f, .40f, .60f};
    const size_t slot = frame % kFrames;
    const float *held = review->held + (slot * kPaths + kRepeatPath) * kPrefixes;
    const float *emitted = review->emitted + (slot * kPaths + kRepeatPath) * kTokens;
#ifndef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
    lexical_path (*history)[kTokens] = review->lexical_history;
#endif
    lexical_path *current = history[frame % kLexicalRing];
    const float first = fminf(5.f, fmaxf(-32.f, emitted[0] - held[0]));
    current[0] = (lexical_path){first, first, frame};
    for (unsigned token = 1; token < kTokens; ++token) {
        lexical_path best = {-INFINITY, -INFINITY, 0};
        for (unsigned gap = 1; gap <= kLexicalGap && gap <= frame; ++gap) {
            const lexical_path *previous = &history[(frame - gap) % kLexicalRing][token - 1];
            const float total = previous->total - penalty[gap - 1];
            if (total > best.total)
                best = (lexical_path){total, previous->weakest, previous->start};
        }
        float local = emitted[token] - held[token];
#ifdef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
        if (token == 3)
            local = fmaxf(local, alternate_vowel);
#endif
        const float margin = fminf(5.f, fmaxf(-32.f, local));
        current[token] = (lexical_path){best.total + margin, fminf(best.weakest, margin), best.start};
    }
    return current[kTokens - 1];
}

int r1_sherpa_review_lexical_repeat(r1_sherpa_review *review, r1_sherpa_proposal *proposal)
{
    if (!review || !proposal || review->failed ||
        review->next_frame - review->lexical_scanned > kBatch)
        return -1;
#ifdef R1_ADLA_RESEARCH_LAZY_PATHS
    if (review->lexical_scanned < review->next_frame &&
        prepare_repeat_paths(review, review->lexical_scanned))
        return -1;
#endif
    int offered = 0;
#ifdef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
    int alternate_found = 0;
    uint64_t alternate_ready = 0;
    r1_sherpa_proposal alternate = {0};
#endif
    while (review->lexical_scanned < review->next_frame) {
        const uint64_t frame = review->lexical_scanned++;
        const uint64_t ready = review->ready[frame % kFrames];
#ifdef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
        const lexical_path path = lexical_step(review, frame, review->lexical_history, -INFINITY);
#else
        const lexical_path path = lexical_step(review, frame);
#endif
        const int above = path.total / kTokens + .20f * path.weakest >= 2.25f;
        if (above && !review->lexical_above &&
            (!review->lexical_offered || ready - review->lexical_last_offer >= 10400)) {
            if (ready < 520 || frame > (ready - 520) / kFrameSamples)
                return -1;
            const uint64_t first = path.start * kFrameSamples;
            *proposal = (r1_sherpa_proposal){2, 0, first > 120 ? first - 120 : 0,
                                             frame * kFrameSamples + 520};
            review->lexical_last_offer = ready;
            review->lexical_offered = 1;
            offered = 1;
        }
        review->lexical_above = above;
#ifdef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
        const lexical_path other = lexical_step(review, frame, review->alternate_history,
                                                review->alternate_first_vowel[frame % kFrames]);
        const int alternate_above = other.total / kTokens + .20f * other.weakest >= 2.25f;
        if (!above && alternate_above && !review->alternate_above &&
            (!review->alternate_offered || ready - review->alternate_last_offer >= 10400)) {
            if (ready < 520 || frame > (ready - 520) / kFrameSamples)
                return -1;
            const uint64_t first = other.start * kFrameSamples;
            alternate = (r1_sherpa_proposal){2, 0, first > 120 ? first - 120 : 0, frame * kFrameSamples + 520};
            alternate_ready = ready;
            alternate_found = 1;
        }
        review->alternate_above = alternate_above;
#endif
    }
#ifdef R1_ADLA_RESEARCH_K2_ALTERNATE_FIRST_VOWEL
    /* Preserve the canonical offer and its cooldown when the two paths cross in one batch. */
    if (!offered && alternate_found) {
        *proposal = alternate;
        review->alternate_last_offer = alternate_ready;
        review->alternate_offered = 1;
        return 1;
    }
#endif
    return offered;
}

#ifdef R1_ADLA_RESEARCH_K2_VOWEL_ANTECEDENT
int r1_sherpa_review_lexical_tail_supported(const r1_sherpa_review *review, uint64_t end_sample)
{
    enum { lexical_center = 520, house_terminal_path = 14, rising_u_terminal_path = 13 };
    if (!review || review->failed || end_sample < lexical_center ||
        (end_sample - lexical_center) % kFrameSamples)
        return 0;
    const uint64_t frame = (end_sample - lexical_center) / kFrameSamples;
    if (frame >= review->next_frame || review->next_frame - frame > kBatch)
        return 0;

    /* Compare the alternatives under the same decoder prefix and encoder frame. */
    const unsigned terminal = kTokens - 1;
    const unsigned context = review->index[kRepeatPath][terminal];
    if (review->index[house_terminal_path][terminal] != context ||
        review->index[rising_u_terminal_path][terminal] != context)
        return 0;
    const float *emitted = review->emitted + (frame % kFrames) * kPaths * kTokens;
    const float target = emitted[kRepeatPath * kTokens + terminal];
    const float house = emitted[house_terminal_path * kTokens + terminal];
    const float rising_u = emitted[rising_u_terminal_path * kTokens + terminal];
#ifdef R1_ADLA_RESEARCH_K2_STRICT_TERMINAL_VOWEL
    const float minimum_margin = -4.75f;
#else
    const float minimum_margin = -5.f;
#endif
    return isfinite(target) && isfinite(house) && isfinite(rising_u) &&
        target - fmaxf(house, rising_u) > minimum_margin;
}
#endif
#endif

static const float *find_projection(const r1_sherpa_review *review, r1_review_decoder_context prefix)
{
    for (unsigned c = 0; c < kContexts; ++c) {
        if (review->contexts[c * 2] == prefix.older && review->contexts[c * 2 + 1] == prefix.newer)
            return review->fixed_projections + c * kDim;
    }
    return NULL;
}

static int review_frame(void *opaque, size_t frame, const r1_review_decoder_context *prefixes,
    size_t count, r1_review_frame_scores *scores)
{
    r1_sherpa_review *review = opaque;
    int64_t pending_tokens[kOpenRows * 2];
    unsigned pending_rows[kOpenRows];
    int keys[kOpenRows];
    unsigned pending = 0;
    for (unsigned i = 0; i < count; ++i) {
        copy_embedding(review, i, review->first + frame);
        const float *projected = find_projection(review, prefixes[i]);
        int key = (prefixes[i].older + 1) * kVocab + prefixes[i].newer;
        r1_projection_cache_entry *entry = &review->open_cache[key % kOpenCacheSlots];
        if (!projected && entry->key_plus_one == key + 1)
            projected = entry->projected;
        if (projected) {
            memcpy(review->decoder_input + i * kDim, projected, kDim * sizeof(float));
        } else {
            pending_tokens[pending * 2] = prefixes[i].older;
            pending_tokens[pending * 2 + 1] = prefixes[i].newer;
            pending_rows[pending] = i;
            keys[pending++] = key;
        }
    }
    if (pending) {
        float newly_projected[kOpenRows * kDim];
        if (!SherpaOnnxRunKeywordReviewDecoder(review->spotter, pending_tokens,
                (int32_t)pending, newly_projected))
            return -1;
        for (unsigned i = 0; i < pending; ++i) {
            r1_projection_cache_entry *entry = &review->open_cache[keys[i] % kOpenCacheSlots];
            const float *projection = newly_projected + i * kDim;
            memcpy(review->decoder_input + pending_rows[i] * kDim, projection, sizeof entry->projected);
            memcpy(entry->projected, projection, sizeof entry->projected);
            entry->key_plus_one = keys[i] + 1;
        }
    }
    if (join(review, (unsigned)count))
        return -1;
    for (size_t i = 0; i < count; ++i) {
        const float *logits = review->logits + i * kVocab;
        scores[i].held = hold_probability(logits);
        memcpy(scores[i].token, logits, sizeof scores[i].token);
    }
    return 0;
}

#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
static enum r1_review_decision review_score(r1_sherpa_review *review,
    unsigned word, int sandhi, uint64_t start_sample, uint64_t end_sample,
    uint64_t ready_sample, r1_sherpa_review_result *result, int *greeting_alternate)
#else
enum r1_review_decision r1_sherpa_review_score(r1_sherpa_review *review,
    unsigned word, int sandhi, uint64_t start_sample, uint64_t end_sample,
    uint64_t ready_sample, r1_sherpa_review_result *result)
#endif
{
    if (!review || !result || review->failed || ready_sample > review->available_sample ||
        start_sample >= end_sample || end_sample > ready_sample || word < 1 || word > 2 ||
        (sandhi != 0 && (sandhi != 1 || word != 1)))
        return R1_REVIEW_INVALID;
    uint64_t crop = start_sample > R1_SHERPA_REVIEW_PREROLL_SAMPLES ?
        start_sample - R1_SHERPA_REVIEW_PREROLL_SAMPLES : 0;
    uint64_t first = crop / kFrameSamples;
    uint64_t stop = review->next_frame;
    if (first >= stop || stop - first > kFrames)
        return R1_REVIEW_INVALID;
    while (stop > first && review->ready[(stop - 1) % kFrames] > ready_sample)
        --stop;
    if (first == stop)
        return R1_REVIEW_INVALID;
#ifdef R1_ADLA_RESEARCH_LAZY_PATHS
    uint64_t path_stop = stop;
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    /* Fixed paths only finish through the reviewer's three-frame end window.
     * Open-beam review still sees all frames through the PCM watermark. */
    const uint64_t end_frame = end_sample / kFrameSamples;
    if (end_frame < stop && stop - end_frame > 4)
        path_stop = end_frame + 4;
#endif
    if (prepare_paths(review, first, path_stop))
        return R1_REVIEW_INVALID;
#else
    uint64_t path_stop = stop;
#endif
    review->first = first;
    size_t frames = (size_t)(stop - first);
    r1_review_candidate candidate = {.crop_sample = crop, .start_sample = start_sample,
        .end_sample = end_sample, .ready_sample = ready_sample, .word = word, .sandhi = sandhi};
    double probability;
    size_t cached_first = first % kFrames;
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
    float noninitial;
    if (r1_review_score_paths_with_greeting(&candidate, review->held + cached_first * kPaths * kPrefixes,
            review->emitted + cached_first * kPaths * kTokens, (size_t)(path_stop - first),
            greeting_alternate ? &noninitial : NULL))
        return R1_REVIEW_INVALID;
    if (greeting_alternate) {
        const float rival = fmaxf(candidate.paths[1].score, fmaxf(candidate.paths[2].score, candidate.paths[3].score));
        *greeting_alternate = noninitial >= -4.f && candidate.paths[0].score - rival >= 6.f;
    }
#else
    if (r1_review_score_paths(&candidate, review->held + cached_first * kPaths * kPrefixes,
            review->emitted + cached_first * kPaths * kTokens, (size_t)(path_stop - first)))
        return R1_REVIEW_INVALID;
#endif
#ifdef R1_ADLA_RESEARCH_SHERPA_K1_NEAR
    if (word == 1)
        review->greeting_margin = candidate.paths[0].score - candidate.paths[2].score;
#endif
#if defined(R1_ADLA_RESEARCH_REPEAT_MIDGAP) || defined(R1_ADLA_RESEARCH_REPEAT_SCORE_SLOPE)
    if (word == 2) {
        const float rival = fmaxf(candidate.paths[0].score,
            fmaxf(candidate.paths[2].score, candidate.paths[3].score));
        review->repeat_margin = candidate.paths[1].score - rival;
    }
#endif
    enum r1_review_decision decision = r1_review_quick(&candidate, &probability);
    int used_beam = decision == R1_REVIEW_NEEDS_BEAM;
    if (used_beam) {
        r1_review_beam_storage beam[R1_REVIEW_BEAM_WIDTH];
        r1_review_beam_path paths[R1_REVIEW_BEAM_WIDTH];
        size_t count;
        if (r1_review_decode_beam(frames, review_frame, review, beam, &count))
            return R1_REVIEW_INVALID;
        for (size_t i = 0; i < count; ++i)
            paths[i] = (r1_review_beam_path){beam[i].tokens, beam[i].frames, beam[i].count, beam[i].gain};
        decision = r1_review_full(&candidate, paths, count, &probability);
    }
    if (decision != R1_REVIEW_INVALID)
        *result = (r1_sherpa_review_result){probability, used_beam};
    return decision;
}

#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
enum r1_review_decision r1_sherpa_review_score(r1_sherpa_review *review,
    unsigned word, int sandhi, uint64_t start_sample, uint64_t end_sample,
    uint64_t ready_sample, r1_sherpa_review_result *result)
{
    return review_score(review, word, sandhi, start_sample, end_sample, ready_sample, result, NULL);
}
#endif

#ifdef R1_ADLA_RESEARCH_SHERPA_K1_NEAR
int r1_sherpa_review_greeting_near_wins(const r1_sherpa_review *review)
{
    return review->greeting_margin < -6.f;
}
#endif

#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
static repeat_completion advance(search *state, const r1_sherpa_review *review, uint64_t frame, unsigned pronunciation)
{
    const size_t current = frame % kFrames;
    const float *held = review->held + current * kPaths * kPrefixes;
    const float *wait = held + pronunciation * kPrefixes;
    const float *emit = review->emitted + (current * kPaths + pronunciation) * kTokens;
    const float blank = held[0];
    prefix best = {.score = -INFINITY, .weakest = -INFINITY};
    uint64_t best_start = 0;
    const uint64_t first = frame > kMaxAge ? frame - kMaxAge : 0;
    for (uint64_t start = first; start < frame; ++start) {
        prefix *path = state->starts[start % (kMaxAge + 1)];
        const uint64_t age = frame - start;
        if (age >= kMinAge) {
            prefix complete = path[kTokens - 2];
            complete.score = complete.score + emit[kTokens - 1] - blank;
            complete.weakest = fminf(complete.weakest, emit[kTokens - 1]);
            complete.tokens[kTokens - 1] = frame;
            if (complete.score > best.score) {
                best = complete;
                best_start = start;
            }
        }
        for (int step = kTokens - 2; step > 0; --step) {
            const float emission = path[step - 1].score + emit[step] - blank;
            path[step].score += wait[step + 1] - blank;
            if (emission > path[step].score) {
                path[step] = path[step - 1];
                path[step].score = emission;
                path[step].weakest = fminf(path[step].weakest, emit[step]);
                path[step].tokens[step] = frame;
            }
        }
        path[0].score += wait[1] - blank;
    }
    prefix *seed = state->starts[frame % (kMaxAge + 1)];
    seed[0] = (prefix){.score = emit[0] - blank, .weakest = emit[0], .tokens = {frame}};
    for (unsigned step = 1; step < kTokens - 1; ++step)
        seed[step] = (prefix){.score = -INFINITY, .weakest = -INFINITY};
    return (repeat_completion){best, best_start * kFrameSamples, frame * kFrameSamples};
}


#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
static int eligible_greeting(const repeat_completion *point)
{
    const uint64_t span = point->end - point->start;
    if (point->path.score < -5.f || point->path.weakest < -8.f || span < 7680 || span > 25600)
        return 0;
    for (unsigned i = 0; i + 1 < kTokens; ++i) {
        if (point->path.tokens[i + 1] - point->path.tokens[i] > (i == 3 ? 8u : 10u))
            return 0;
    }
    return 1;
}

int r1_sherpa_review_rescan_greeting(r1_sherpa_review *review, uint64_t ready,
    r1_sherpa_proposal *proposal, r1_sherpa_review_result *score,
    int (*probe)(void *, const r1_sherpa_proposal *, float *), void *pcm)
{
    if (!review || !proposal || !score || !probe || review->failed || ready != review->available_sample)
        return 0;
    enum { warmup = 48, pronunciations = 3 };
    const uint64_t stop = review->next_frame;
    const uint64_t first = stop > warmup ? stop - warmup : 0;
    const uint64_t last_batch = stop > kBatch ? stop - kBatch : 0;
#ifdef R1_ADLA_RESEARCH_LAZY_PATHS
    if (prepare_paths(review, first, stop))
        return -1;
#endif
    repeat_completion completions[kBatch][pronunciations];
    for (unsigned path = 0; path < pronunciations; ++path) {
        for (unsigned i = 0; i <= kMaxAge; ++i)
            for (unsigned j = 0; j < kTokens - 1; ++j)
                review->greeting_state.starts[i][j] = (prefix){.score = -INFINITY, .weakest = -INFINITY};
        for (uint64_t frame = first; frame < stop; ++frame) {
            repeat_completion point = advance(&review->greeting_state, review, frame, path);
            if (frame >= last_batch)
                completions[frame - last_batch][path] = point;
        }
    }

    const repeat_completion invalid = {.path = {.score = -INFINITY, .weakest = -INFINITY}};
    repeat_completion ranked[2] = {invalid, invalid};
    unsigned chosen[2] = {0, 0};
    for (uint64_t frame = last_batch; frame < stop; ++frame) {
        for (unsigned path = 0; path < pronunciations; ++path) {
            const repeat_completion point = completions[frame - last_batch][path];
            if (!eligible_greeting(&point))
                continue;
            for (unsigned pos = 0; pos < 2; ++pos) {
                const int same_span = ranked[pos].start == point.start && ranked[pos].end == point.end;
                if (point.path.score > ranked[pos].path.score) {
                    if (pos == 0 && !same_span) {
                        ranked[1] = ranked[0];
                        chosen[1] = chosen[0];
                    }
                    ranked[pos] = point;
                    chosen[pos] = path;
                    break;
                }
                if (same_span)
                    break;
            }
        }
    }
    for (unsigned pos = 0; pos < 2 && isfinite(ranked[pos].path.score); ++pos) {
        const r1_sherpa_proposal offer = {1, chosen[pos] == 2, ranked[pos].start, ranked[pos].end};
        int alternate = 0;
        *score = (r1_sherpa_review_result){-1, 0};
        const enum r1_review_decision decision = review_score(review, 1, offer.sandhi,
            offer.start_sample, offer.end_sample, ready, score, &alternate);
        if (decision == R1_REVIEW_INVALID)
            continue;
        float terminal;
        if (alternate && probe(pcm, &offer, &terminal) && terminal >= 0.f) {
            *proposal = offer;
            return 2;
        }
        if (decision == R1_REVIEW_ACCEPT && score->probability >= .82) {
            *proposal = offer;
            return 1;
        }
    }
    return 0;
}
#endif

static int eligible_completion(const repeat_completion *completion)
{
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
    const uint64_t span = completion->end - completion->start;
    if (span < 9600)
        return span >= 8320 && completion->path.score >= 0.f && completion->path.weakest >= -2.f;
#endif
    return completion->path.score >= -8 && completion->path.weakest >= -10 &&
        completion->end - completion->start >= 9600;
}

static uint64_t repeat_max_gap(const repeat_completion *completion)
{
    uint64_t worst_gap = 0;
    for (unsigned i = 0; i + 1 < kTokens; ++i) {
        const uint64_t gap = completion->path.tokens[i + 1] - completion->path.tokens[i];
        if (gap > worst_gap)
            worst_gap = gap;
    }
    return worst_gap;
}

enum repeat_completion_status {
    REPEAT_COMPLETION_REJECTED,
    REPEAT_COMPLETION_ACCEPTED,
    REPEAT_COMPLETION_LOW_CONFIDENCE
};

static enum repeat_completion_status accept_completion(r1_sherpa_review *review, uint64_t ready,
    const repeat_completion *completion, r1_sherpa_review_result *score)
{
#if defined(R1_ADLA_RESEARCH_REPEAT_MIDGAP) || defined(R1_ADLA_RESEARCH_REPEAT_SCORE_SLOPE)
    review->repeat_margin = -INFINITY;
    *score = (r1_sherpa_review_result){.probability = -1.0};
#endif
    if (!eligible_completion(completion))
        return REPEAT_COMPLETION_REJECTED;
    score->probability = -1;
    score->used_beam = 0;
    const int decision = r1_sherpa_review_score(review, 2, 0, completion->start, completion->end, ready, score);
    if (decision != R1_REVIEW_ACCEPT)
        return REPEAT_COMPLETION_REJECTED;
    const uint64_t span = completion->end - completion->start;
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
    if (span < 9600)
        return score->probability >= .95 ? REPEAT_COMPLETION_ACCEPTED : REPEAT_COMPLETION_REJECTED;
#endif
    const int cohesive = span <= 19200 && completion->path.score >= -4 &&
        completion->path.weakest >= -5 && repeat_max_gap(completion) <= 6;
    const double minimum = cohesive ? .72 : span <= 19200 ? .80 : .95;
    return score->probability >= minimum ? REPEAT_COMPLETION_ACCEPTED : REPEAT_COMPLETION_LOW_CONFIDENCE;
}

#ifdef R1_ADLA_RESEARCH_REPEAT_SCORE_SLOPE
static int confirm_repeat_score_slope(const repeat_completion *completion, float margin, double probability)
{
    const double minimum = .72 + .02 * fmax(0., -4. - completion->path.score);
    return probability >= minimum && isfinite(margin) && margin >= 1.f && completion->path.weakest >= -5.f &&
        completion->end - completion->start <= 19200 && repeat_max_gap(completion) <= 4;
}
#endif

#ifdef R1_ADLA_RESEARCH_REPEAT_MIDGAP
static int confirm_repeat_midgap(const repeat_completion *completion, float margin)
{
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
    if (completion->end - completion->start < 9600)
        return 0;
#endif
    if (completion->path.score < -1.f || completion->path.weakest < -2.f ||
        !isfinite(margin) || margin < -1.f || completion->end - completion->start > 19200)
        return 0;
    const uint64_t *tokens = completion->path.tokens;
    if (tokens[4] - tokens[3] != 8)
        return 0;
    for (unsigned i = 0; i + 1 < kTokens; ++i) {
        if (tokens[i + 1] - tokens[i] > 8)
            return 0;
    }
    return 1;
}
#endif

#ifdef R1_ADLA_RESEARCH_REPEAT_FALLBACK
int r1_sherpa_review_repeat_with_tail_check(r1_sherpa_review *review, uint64_t ready,
    r1_sherpa_proposal *proposal, r1_sherpa_review_result *score,
    uint64_t token_samples[R1_REVIEW_TOKENS_PER_PATH],
    int (*tail_ok)(const void *, const r1_sherpa_proposal *), const void *pcm)
#else
int r1_sherpa_review_repeat(r1_sherpa_review *review, uint64_t ready,
    r1_sherpa_proposal *proposal, r1_sherpa_review_result *score,
    uint64_t token_samples[R1_REVIEW_TOKENS_PER_PATH])
#endif
{
    if (!review || !proposal || !score || !token_samples || ready != review->available_sample || review->failed)
        return 0;

    repeat_completion best = {.path = {.score = -INFINITY, .weakest = -INFINITY}};
#ifdef R1_ADLA_RESEARCH_REPEAT_MIDGAP
    int midgap = 0;
#endif
#ifdef R1_ADLA_RESEARCH_REPEAT_FALLBACK
    repeat_completion eligible = best, alternate = best;
#endif
    while (review->repeat_scanned < review->next_frame) {
#ifdef R1_ADLA_RESEARCH_LAZY_PATHS
        if (review->repeat_scanned % kBatch == 0 && prepare_repeat_paths(review, review->repeat_scanned))
            return -1;
#endif
        repeat_completion point = advance(&review->repeat_state, review, review->repeat_scanned++, kRepeatPath);
        if (point.path.score > best.path.score)
            best = point;
#ifdef R1_ADLA_RESEARCH_REPEAT_FALLBACK
        if (tail_ok && eligible_completion(&point)) {
            if (point.path.score > eligible.path.score) {
                alternate = eligible;
                eligible = point;
            } else if (point.path.score > alternate.path.score) {
                alternate = point;
            }
        }
#endif
    }
    const enum repeat_completion_status primary_status = accept_completion(review, ready, &best, score);
    if (primary_status != REPEAT_COMPLETION_ACCEPTED) {
#ifdef R1_ADLA_RESEARCH_REPEAT_FALLBACK
        if (!tail_ok)
            return 0;
#if defined(R1_ADLA_RESEARCH_REPEAT_MIDGAP) || defined(R1_ADLA_RESEARCH_REPEAT_SCORE_SLOPE)
        const r1_sherpa_review_result primary = *score;
        const float primary_margin = review->repeat_margin;
#endif
        if (best.start != eligible.start || best.end != eligible.end)
            alternate = eligible;
        const r1_sherpa_proposal offer = {2, 0, alternate.start, alternate.end};
        if (eligible_completion(&alternate) && tail_ok(pcm, &offer) &&
            accept_completion(review, ready, &alternate, score) == REPEAT_COMPLETION_ACCEPTED) {
            best = alternate;
#ifdef R1_ADLA_RESEARCH_REPEAT_SCORE_SLOPE
        } else if (primary_status == REPEAT_COMPLETION_LOW_CONFIDENCE &&
            confirm_repeat_score_slope(&best, primary_margin, primary.probability)) {
            *score = primary;
#endif
        } else {
#ifdef R1_ADLA_RESEARCH_REPEAT_MIDGAP
            const r1_sherpa_proposal fallback = {2, 0, best.start, best.end};
            if (primary.probability < 0 || !confirm_repeat_midgap(&best, primary_margin) ||
                !tail_ok(pcm, &fallback))
                return 0;
            *score = primary;
            midgap = 1;
#else
            return 0;
#endif
        }
#else
        return 0;
#endif
    }
    *proposal = (r1_sherpa_proposal){2, 0, best.start, best.end};
    for (unsigned i = 0; i < kTokens; ++i)
        token_samples[i] = best.path.tokens[i] * kFrameSamples;
#ifdef R1_ADLA_RESEARCH_REPEAT_MIDGAP
    if (midgap)
        return R1_SHERPA_REPEAT_MIDGAP;
#endif
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
    if (best.end - best.start < 9600 && score->probability >= .95)
        return R1_SHERPA_SHORT_REPEAT;
#endif
    return 1;
}
#ifdef R1_ADLA_RESEARCH_REPEAT_FALLBACK
int r1_sherpa_review_repeat(r1_sherpa_review *review, uint64_t ready,
    r1_sherpa_proposal *proposal, r1_sherpa_review_result *score,
    uint64_t token_samples[R1_REVIEW_TOKENS_PER_PATH])
{
    return r1_sherpa_review_repeat_with_tail_check(review, ready, proposal, score, token_samples, NULL, NULL);
}
#endif
#endif
