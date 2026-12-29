#include "r1_transducer_review.h"

#include <math.h>

static int compare_tokens(const r1_review_beam_storage *a, const r1_review_beam_storage *b)
{
    size_t common = a->count < b->count ? a->count : b->count;
    for (size_t i = 0; i < common; ++i) {
        if (a->tokens[i] != b->tokens[i])
            return (int)a->tokens[i] - (int)b->tokens[i];
    }
    return (int)a->count - (int)b->count;
}

static int ranks_before(const r1_review_beam_storage *a, const r1_review_beam_storage *b)
{
    return a->gain > b->gain || (a->gain == b->gain && compare_tokens(a, b) < 0);
}

static void offer(r1_review_beam_storage *beam, size_t *count, const r1_review_beam_storage *candidate)
{
    size_t slot = 0;
    while (slot < *count && compare_tokens(candidate, &beam[slot]))
        ++slot;
    if (slot < *count) {
        /* Equal scores keep the frame marks from the earlier expansion. */
        if (candidate->gain <= beam[slot].gain)
            return;
    } else if (slot < R1_REVIEW_BEAM_WIDTH) {
        ++*count;
    } else {
        --slot;
        if (!ranks_before(candidate, &beam[slot]))
            return;
    }
    while (slot && ranks_before(candidate, &beam[slot - 1])) {
        beam[slot] = beam[slot - 1];
        --slot;
    }
    beam[slot] = *candidate;
}

static int top_tokens(const r1_review_frame_scores *scores,
    unsigned top[R1_REVIEW_BEAM_WIDTH])
{
    for (unsigned i = 0; i < R1_REVIEW_BEAM_WIDTH; ++i)
        top[i] = 0;
    /* The first three IDs are blank, end-of-sentence and unknown. */
    for (unsigned token = 3; token < R1_REVIEW_VOCABULARY; ++token) {
        float value = scores->token[token];
        if (!isfinite(value))
            return -1;
        unsigned slot = R1_REVIEW_BEAM_WIDTH;
        while (slot && (!top[slot - 1] || value > scores->token[top[slot - 1]])) {
            if (slot < R1_REVIEW_BEAM_WIDTH)
                top[slot] = top[slot - 1];
            --slot;
        }
        if (slot < R1_REVIEW_BEAM_WIDTH)
            top[slot] = token;
    }
    return 0;
}

static r1_review_decoder_context prefix(const r1_review_beam_storage *path)
{
    size_t n = path->count;
    if (!n)
        return (r1_review_decoder_context){-1, 0};
    if (n == 1)
        return (r1_review_decoder_context){0, (int16_t)path->tokens[0]};
    return (r1_review_decoder_context){(int16_t)path->tokens[n - 2], (int16_t)path->tokens[n - 1]};
}

int r1_review_decode_beam(size_t frame_count, r1_review_frame_provider provider,
    void *context, r1_review_beam_storage result[R1_REVIEW_BEAM_WIDTH], size_t *result_count)
{
    if (!frame_count || frame_count > R1_REVIEW_MAX_FRAMES || !provider || !result || !result_count)
        return -1;
    r1_review_beam_storage storage[2][R1_REVIEW_BEAM_WIDTH] = {0};
    r1_review_beam_storage *live = storage[0], *next = storage[1];
    size_t live_count = 1;
    double silence = 0;
    for (size_t frame = 0; frame < frame_count; ++frame) {
        r1_review_decoder_context contexts[R1_REVIEW_BEAM_WIDTH + 1];
        r1_review_frame_scores scores[R1_REVIEW_BEAM_WIDTH + 1];
        for (size_t i = 0; i < live_count; ++i)
            contexts[i] = prefix(&live[i]);
        contexts[live_count] = (r1_review_decoder_context){-1, 0};
        if (provider(context, frame, contexts, live_count + 1, scores) ||
            !isfinite(scores[live_count].held))
            return -1;
        silence += scores[live_count].held;
        size_t next_count = 0;
        for (size_t i = 0; i < live_count; ++i) {
            unsigned top[R1_REVIEW_BEAM_WIDTH];
            if (top_tokens(&scores[i], top) || !isfinite(scores[i].held))
                return -1;
            r1_review_beam_storage candidate = live[i];
            candidate.gain += scores[i].held;
            offer(next, &next_count, &candidate);
            candidate.frames[candidate.count] = (uint16_t)frame;
            ++candidate.count;
            for (unsigned j = 0; j < R1_REVIEW_BEAM_WIDTH; ++j) {
                candidate.tokens[candidate.count - 1] = (uint16_t)top[j];
                candidate.gain = live[i].gain + scores[i].token[top[j]];
                offer(next, &next_count, &candidate);
            }
        }
        r1_review_beam_storage *prior = live;
        live = next;
        next = prior;
        live_count = next_count;
    }
    for (size_t i = 0; i < live_count; ++i) {
        result[i] = live[i];
        result[i].gain -= silence;
    }
    *result_count = live_count;
    return 0;
}
