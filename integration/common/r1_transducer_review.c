#include "r1_transducer_review.h"

#include <math.h>

enum { kFrameSamples = 640, kSampleRate = 16000, kQuickFeatures = 11,
       kFullFeatures = 19, kPhraseTokens = R1_REVIEW_TOKENS_PER_PATH,
       kPrefixes = kPhraseTokens + 1 };

enum path_group { kGreeting, kRepeated, kNearGreeting, kNearRepeated };

/* Frozen FP32 Zipformer review calibration. Fold order is 0, then 1.
 * Inputs retain the original feature order. Each last coefficient is the
 * intercept after folding the training mean and scale into the weights. */
static const double quick_heads[2][2][kQuickFeatures + 1] = {
    {
        {
            0.4995820414464687, -1.0806411512105896, 0.5357141578487467, -0.03130245375739739,
            -0.03130245375739739, -2.573671933167292, 5.614677810395944, 0,
            0.5050523805674612, 0.5050523805674612, 1.159866606283204, -1.575449733714695
        },
        {
            0.3723831044916708, -0.1501525358219822, 0.5862665375899395, 0.26920628574551625,
            0.26920628574551625, -2.461329354994948, -9.529239337346803, 0,
            -0.4932771677494995, -0.4932771677494995, -0.006811609530540079, 3.4853763793874757
        },
    },
    {
        {
            -0.3821803889868015, -0.774400971285962, 0.5947355131815295, 2.6441669044099863,
            2.6441669044099863, -0.7610891250267017, -0.2904449428894529, 0,
            -0.9795335497048938, -0.9795335497048938, 1.994084051056343, -0.9114626414105413
        },
        {
            -1.422537770371653, 0.45219456480545916, 2.0317760491216816, 2.1037620014982807,
            2.1037620014982807, -1.452679912296413, -2.695418205372282, 0,
            0.3262339994859107, 0.3262339994859107, -0.3940035048227642, -1.7204581375370749
        },
    },
};
static const double full_heads[2][2][kFullFeatures + 1] = {
    {
        {
            -0.2567414440398683, -0.7912337872241314, 0.05008749001227044, -0.21109433573724157,
            -0.21109433573724157, -2.095486276341893, 6.687409153107421, 0,
            0.6508770152303565, 0.6508770152303565, 0.9233807206983587, -0.5422062303756154,
            1.0260612279448187, -1.4929381012628544, 1.2680472523957298, -0.6261983177120175,
            1.5945315584143365, -0.25345992891887903, -0.24968438259521994, -1.8124078638479872
        },
        {
            -0.34860866900098453, -0.22463393474105403, 0.24839437890152682, 0.5538308931295957,
            0.5538308931295957, -2.133109332671044, -7.270871470615254, 0,
            -0.5974484818949712, -0.5974484818949712, -0.04531854012195241, -0.6701006265841308,
            0.8929369191683083, -0.8000810467233429, 0.75117379964717, -1.0737424647744163,
            1.399728807554291, -1.4340561579078444, 0.6434839789195569, 4.101599882256811
        },
    },
    {
        {
            -0.3895253888403725, -0.46258340750758015, -0.17122705688503478, 2.1931361219484784,
            2.1931361219484784, -0.43099816551142384, -0.07281620410972985, 0,
            -0.22348044941480355, -0.22348044941480355, 1.9728363680300096, -0.6076461998822641,
            0.8897293488671772, -0.7527991912910512, 0.3090866310528487, -3.755619447038834,
            3.218246076654766, -2.6950101674566254, 0.13190388708632922, 2.1018323373539425
        },
        {
            -0.6048202800720976, 0.07001298048273522, 0.6163273780759094, 0.6676163811895582,
            0.6676163811895582, -0.4929244953756562, -1.0804067326039501, 0,
            0.09092142062873877, 0.09092142062873877, -0.20394515221776144, -1.524716083262009,
            1.9369411339222486, -1.0746059706068718, 1.376672800140584, 1.6405523807915765,
            0, -2.9054117008833735, 0.38479922448509357, 3.1501853937443576
        },
    },
};

/* Frozen token IDs for the checked Zipformer vocabulary. */
const uint16_t r1_review_pronunciations[R1_REVIEW_PRONUNCIATIONS][kPhraseTokens] = {
    {131, 250, 88, 249, 179, 124, 178, 240},
    {131, 206, 88, 249, 179, 124, 178, 240},
    {131, 206, 88, 192, 179, 124, 178, 240},
    {179, 124, 178, 240, 179, 124, 178, 240},
    {131, 250, 88, 249, 179, 124, 178, 243},
    {131, 206, 88, 249, 179, 124, 178, 243},
    {131, 250, 88, 249, 179, 124, 178, 217},
    {131, 206, 88, 249, 179, 124, 178, 217},
    {131, 250, 88, 249, 179, 124, 77, 189},
    {131, 250, 88, 249, 179, 124, 80, 206},
    {131, 250, 88, 249, 131, 250, 88, 249},
    {131, 206, 88, 249, 131, 206, 88, 249},
    {179, 124, 178, 243, 179, 124, 178, 243},
    {179, 124, 178, 217, 179, 124, 178, 217},
    {179, 124, 178, 240, 179, 124, 178, 243},
    {179, 124, 178, 243, 179, 124, 178, 240},
    {179, 124, 77, 189, 179, 124, 77, 189},
    {179, 124, 77, 215, 179, 124, 77, 215}
};

static const unsigned group_start[R1_REVIEW_PATH_GROUPS + 1] = {0, 3, 4, 12, 18};

static double clip(double value, double bound)
{
    return fmax(-bound, fmin(bound, value));
}

static unsigned min(unsigned a, unsigned b)
{
    return a < b ? a : b;
}

static double evaluate(const double *head, const double *features, size_t count)
{
    double affine = head[count];
    for (size_t i = 0; i < count; ++i)
        affine += head[i] * features[i];
    return 1.0 / (1.0 + exp(-clip(affine, 30.0)));
}

static int candidate_frames(const r1_review_candidate *candidate, int *first, int *last)
{
    if (!candidate || candidate->word < 1 || candidate->word > 2 ||
        (candidate->sandhi != 0 && candidate->sandhi != 1) ||
        (candidate->word == 2 && candidate->sandhi) ||
        candidate->crop_sample > candidate->start_sample ||
        candidate->start_sample >= candidate->end_sample ||
        candidate->end_sample > candidate->ready_sample)
        return -1;

    uint64_t origin = candidate->crop_sample / kFrameSamples;
    uint64_t end_frame = candidate->end_sample / kFrameSamples - origin;
    if (end_frame >= R1_REVIEW_MAX_FRAMES)
        return -1;
    *first = (int)(candidate->start_sample / kFrameSamples - origin);
    *last = (int)end_frame;
    return 0;
}

static r1_review_path_score score_path(const float *held, const float *emitted,
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
    int frame_count, unsigned path, int first, int last, float *noninitial)
#else
    int frame_count, unsigned path, int first, int last)
#endif
{
    float score[kPhraseTokens], weakest[kPhraseTokens];
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
    float remaining[kPhraseTokens];
    if (noninitial)
        *noninitial = -INFINITY;
#endif
    r1_review_path_score best = {-INFINITY, -INFINITY, -1};
    for (int i = 0; i < kPhraseTokens; ++i) {
        score[i] = -INFINITY;
        weakest[i] = -INFINITY;
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
        remaining[i] = -INFINITY;
#endif
    }
    /* Descending prefixes allow at most one emission per encoder frame. */
    for (int frame = 0; frame < frame_count; ++frame) {
        size_t frame_base = (size_t)frame * R1_REVIEW_PRONUNCIATIONS;
        float silence = held[frame_base * kPrefixes];
        const float *wait = held + (frame_base + path) * kPrefixes;
        const float *emit = emitted + (frame_base + path) * kPhraseTokens;
        float initial = first - 3 <= frame && frame <= first + 3 ? 0.f : -INFINITY;
        for (int step = kPhraseTokens - 1; step >= 0; --step) {
            float prefix = step ? score[step - 1] : initial;
            float prior_weakest = step ? weakest[step - 1] : 0.f;
            float emitted_score = prefix + emit[step] - silence;
            float held_score = score[step] + wait[step + 1] - silence;
            float emitted_weakest = fminf(prior_weakest, emit[step]);
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
            const float emitted_remaining = noninitial && step ? fminf(remaining[step - 1], emit[step]) : 0.f;
#endif
            if (step == kPhraseTokens - 1 && last - 3 <= frame && frame <= last + 3 &&
                emitted_score > best.score) {
                best = (r1_review_path_score){emitted_score, emitted_weakest, frame};
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
                if (noninitial)
                    *noninitial = emitted_remaining;
#endif
            }
            if (emitted_score > held_score) {
                score[step] = emitted_score;
                weakest[step] = emitted_weakest;
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
                if (noninitial)
                    remaining[step] = emitted_remaining;
#endif
            } else {
                score[step] = held_score;
            }
        }
    }
    return best;
}

#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
int r1_review_score_paths_with_greeting(r1_review_candidate *candidate, const float *held,
    const float *emitted, size_t frame_count, float *noninitial)
#else
int r1_review_score_paths(r1_review_candidate *candidate, const float *held,
    const float *emitted, size_t frame_count)
#endif
{
    int first, last;
    if (!held || !emitted || !frame_count || frame_count > R1_REVIEW_MAX_FRAMES ||
        candidate_frames(candidate, &first, &last))
        return -1;
    for (size_t i = 0; i < frame_count * R1_REVIEW_PRONUNCIATIONS * kPrefixes; ++i)
        if (!isfinite(held[i]))
            return -1;
    for (size_t i = 0; i < frame_count * R1_REVIEW_PRONUNCIATIONS * kPhraseTokens; ++i)
        if (!isfinite(emitted[i]))
            return -1;
    for (unsigned group = 0; group < R1_REVIEW_PATH_GROUPS; ++group) {
        r1_review_path_score best = {-INFINITY, -INFINITY, -1};
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
        float *greeting = group == 0 ? noninitial : NULL;
        if (greeting)
            *greeting = -INFINITY;
#endif
        for (unsigned path = group_start[group]; path < group_start[group + 1]; ++path) {
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
            float remaining;
            r1_review_path_score score = score_path(held, emitted, (int)frame_count, path, first, last,
                greeting ? &remaining : NULL);
            if (score.score > best.score) {
                best = score;
                if (greeting)
                    *greeting = remaining;
            }
#else
            r1_review_path_score score = score_path(held, emitted, (int)frame_count, path, first, last);
            if (score.score > best.score)
                best = score;
#endif
        }
        best.score = fmaxf(best.score, -160.f);
        best.weakest = fmaxf(best.weakest, -24.f);
        candidate->paths[group] = best;
    }
    return 0;
}

#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
int r1_review_score_paths(r1_review_candidate *candidate, const float *held,
    const float *emitted, size_t frame_count)
{
    return r1_review_score_paths_with_greeting(candidate, held, emitted, frame_count, NULL);
}
#endif

static int base_features(const r1_review_candidate *candidate, double *features)
{
    int first, end_frame;
    if (candidate_frames(candidate, &first, &end_frame))
        return -1;
    for (unsigned i = 0; i < R1_REVIEW_PATH_GROUPS; ++i) {
        const r1_review_path_score *path = &candidate->paths[i];
        if (!isfinite(path->score) || !isfinite(path->weakest) ||
            path->end_frame < -1 || path->end_frame >= R1_REVIEW_MAX_FRAMES)
            return -1;
    }

    unsigned target = candidate->word - 1;
    unsigned other = kRepeated - target;
    unsigned near = kNearGreeting + target;
    const r1_review_path_score *paths = candidate->paths;
    double level = paths[target].score;
    double strongest_near = fmax(paths[kNearGreeting].score, paths[kNearRepeated].score);
    unsigned remainder = candidate->ready_sample % kFrameSamples;
    unsigned rounding = (kFrameSamples - remainder) % kFrameSamples;

    features[0] = clip(level / 12.0, 6.0);
    features[1] = clip(paths[target].weakest / 5.0, 6.0);
    features[2] = clip((level - paths[other].score) / 8.0, 6.0);
    features[3] = clip((level - paths[near].score) / 8.0, 6.0);
    features[4] = clip((level - strongest_near) / 8.0, 6.0);
    features[5] = (double)(candidate->end_sample - candidate->start_sample) / kSampleRate;
    features[6] = ((double)(candidate->ready_sample - candidate->end_sample) + rounding) / kSampleRate;
    features[7] = candidate->sandhi;
    features[8] = clip((paths[target].end_frame - end_frame) / 3.0, 2.0);
    features[9] = clip((paths[other].end_frame - end_frame) / 3.0, 2.0);
    features[10] = clip((paths[near].end_frame - end_frame) / 3.0, 2.0);
    return 0;
}

/* Unit-cost edit distance with free observed tokens at either edge. */
static unsigned edit_distance(const uint16_t *query, unsigned query_count,
    const uint16_t *observed, unsigned observed_count)
{
    unsigned cost[kPhraseTokens + 1];
    for (unsigned i = 0; i <= query_count; ++i)
        cost[i] = i;
    unsigned best = query_count;
    for (unsigned j = 0; j < observed_count; ++j) {
        unsigned diagonal = cost[0];
        for (unsigned i = 1; i <= query_count; ++i) {
            unsigned prior = cost[i];
            unsigned edit = diagonal + (query[i - 1] != observed[j]);
            cost[i] = min(edit, 1 + min(prior, cost[i - 1]));
            diagonal = prior;
        }
        best = min(best, cost[query_count]);
    }
    return best;
}

static unsigned word_distance(unsigned word, unsigned offset, unsigned query_count,
    const uint16_t *observed, unsigned observed_count)
{
    unsigned best = query_count;
    for (unsigned i = group_start[word - 1]; i < group_start[word]; ++i)
        best = min(best, edit_distance(r1_review_pronunciations[i] + offset, query_count,
            observed, observed_count));
    return best;
}

static int collect_tokens(const r1_review_beam_path *path, int low, int high,
    uint16_t *observed, unsigned *count)
{
    if (path->count > R1_REVIEW_MAX_FRAMES ||
        (path->count && (!path->tokens || !path->frames)) || !isfinite(path->gain))
        return -1;
    *count = 0;
    for (size_t i = 0; i < path->count; ++i) {
        int mark = path->frames[i];
        uint16_t token = path->tokens[i];
        if (mark >= R1_REVIEW_MAX_FRAMES || (i && mark <= path->frames[i - 1]) ||
            token < 3 || token >= R1_REVIEW_VOCABULARY)
            return -1;
        if (low <= mark && mark <= high)
            observed[(*count)++] = token;
    }
    return 0;
}

enum r1_review_decision r1_review_quick(const r1_review_candidate *candidate, double *probability)
{
    double features[kQuickFeatures];
    if (!probability || base_features(candidate, features))
        return R1_REVIEW_INVALID;

    unsigned word = candidate->word - 1;
    if (candidate->paths[word].end_frame < 0) {
        /* The finite score floor represents a missing alignment. */
        *probability = 0.0;
        return R1_REVIEW_REJECT;
    }
    *probability = (evaluate(quick_heads[word][0], features, kQuickFeatures) +
                    evaluate(quick_heads[word][1], features, kQuickFeatures)) / 2.0;
    if (fabs(*probability - 0.5) <= 0.2)
        return R1_REVIEW_NEEDS_BEAM;
    return *probability >= 0.5 ? R1_REVIEW_ACCEPT : R1_REVIEW_REJECT;
}

enum r1_review_decision r1_review_full(const r1_review_candidate *candidate,
    const r1_review_beam_path *beam, size_t beam_count, double *probability)
{
    double features[kFullFeatures];
    if (!probability || base_features(candidate, features) ||
        !beam || !beam_count || beam_count > R1_REVIEW_BEAM_WIDTH)
        return R1_REVIEW_INVALID;

    unsigned word = candidate->word;
    unsigned other = 3 - word;
    uint64_t origin = candidate->crop_sample / kFrameSamples;
    int low = (int)(candidate->start_sample / kFrameSamples - origin) - 3;
    int high = (int)(candidate->end_sample / kFrameSamples - origin) + 3;
    uint16_t observed[R1_REVIEW_MAX_FRAMES];
    unsigned target_min = kPhraseTokens;
    unsigned other_min = kPhraseTokens;

    for (size_t i = 0; i < beam_count; ++i) {
        unsigned count;
        if (collect_tokens(&beam[i], low, high, observed, &count) ||
            (i && beam[i].gain > beam[i - 1].gain))
            return R1_REVIEW_INVALID;
        unsigned target_distance = word_distance(word, 0, kPhraseTokens, observed, count);
        unsigned other_distance = word_distance(other, 0, kPhraseTokens, observed, count);
        target_min = min(target_min, target_distance);
        other_min = min(other_min, other_distance);
        if (i == 0) {
            unsigned prefix_count = count / 2 + 1;
            if (prefix_count < 4)
                prefix_count = 4;
            unsigned suffix_start = min(4, count / 2);
            double gain = (double)candidate->paths[word - 1].score - beam[0].gain;
            features[11] = target_distance / 4.0;
            features[12] = ((int)other_distance - (int)target_distance) / 4.0;
            features[15] = word_distance(word, 0, 4, observed, min(count, prefix_count)) / 4.0;
            features[16] = word_distance(word, 4, 4, observed + suffix_start, count - suffix_start) / 4.0;
            features[17] = min(count, 16) / 8.0;
            features[18] = clip(gain / 18.0, 3.0);
        }
    }
    features[13] = target_min / 4.0;
    features[14] = ((int)other_min - (int)target_min) / 4.0;

    if (candidate->paths[word - 1].end_frame < 0) {
        *probability = 0.0;
        return R1_REVIEW_REJECT;
    }
    *probability = (evaluate(full_heads[word - 1][0], features, kFullFeatures) +
                    evaluate(full_heads[word - 1][1], features, kFullFeatures)) / 2.0;
    return *probability >= 0.5 ? R1_REVIEW_ACCEPT : R1_REVIEW_REJECT;
}
