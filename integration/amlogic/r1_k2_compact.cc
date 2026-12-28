#include "r1_k2_compact.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>

#include "r1_k2_compact_weights.inc"
#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
#include "r1_k1_compact_weights.inc"
#endif

namespace {
constexpr size_t kEmbedding = 320;
constexpr size_t kWidth = 48;
constexpr size_t kContext = 5;
constexpr size_t kRoles = 9;
constexpr size_t kPaths = 16;
constexpr size_t kFrames = 40;
constexpr uint64_t kFrameSamples = 640;
constexpr uint64_t kMinSeparation = 9600;
constexpr uint64_t kMinHistoryAge = 2240;
constexpr uint64_t kMaxHistoryAge = 3840;
constexpr float kPrefixPeakConfirmationThreshold = 0.f;

struct Path {
    float total;
    float weak;
    uint64_t first;
};

struct FrameState {
    std::array<float, kRoles - 1> roles;
};

#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
struct GreetingState {
    std::array<std::array<Path, kPaths>, 3> paths{};
    std::array<float, kPaths> second_scores{};
    std::array<float, kPaths> third_scores{};
    uint64_t last_proposal = 0;
    r1_k2_compact_offer offer{};
    bool above = false;
    bool nominated = false;
};
#endif

#ifdef R1_ADLA_RESEARCH_K2_COMPACT_PREFIX_PEAK
constexpr uint64_t kPrefixPeakMinAge = 3520;
constexpr uint64_t kPrefixPeakMaxAge = 5120;
constexpr float kPrefixPeakThreshold = -3.f;

struct PrefixScore {
    uint64_t tick;
    float score;
};
#endif

struct Decoder {
    std::array<std::array<float, kWidth>, kContext> hidden{};
    std::array<std::array<Path, kPaths>, 3> paths{};
    std::array<FrameState, kFrames> frames{};
    uint64_t frame = 0;
    uint64_t last_proposal = 0;
    uint64_t last_trigger = 0;
    uint64_t last_cut = 0;
#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
    GreetingState greeting{};
#endif
#ifdef R1_ADLA_RESEARCH_K2_COMPACT_PREFIX_PEAK
    std::array<PrefixScore, 8> prefix_scores{};
    size_t next_prefix_score = 0;
#endif
    bool full_active = false;
    bool partial_active = false;
    bool nominated = false;
    bool triggered = false;
};

float silu(float v)
{
    return v / (1.0f + std::exp(-v));
}

float clamp(float value, float low, float high)
{
    return std::min(high, std::max(low, value));
}

Path advance(const std::array<Path, kPaths>& history, uint64_t frame, float margin, size_t *previous = nullptr)
{
    Path result{-std::numeric_limits<float>::infinity(), margin, frame};
    for (unsigned gap = 2; gap <= 14 && gap <= frame; ++gap) {
        const auto& prior = history[(frame - gap) % kPaths];
        const float score = prior.total - .10f * std::abs(static_cast<int>(gap) - 5);
        if (score > result.total) {
            result = {score, std::min(margin, prior.weak), prior.first};
            if (previous)
                *previous = (frame - gap) % kPaths;
        }
    }
    result.total += margin;
    return result;
}

std::array<float, kRoles> encode(Decoder& state, const float *frame)
{
    const uint64_t index = state.frame;
    auto& hidden = state.hidden[index % kContext];
    for (size_t j = 0; j < kWidth; ++j) {
        float value = kInputBias[j];
        for (size_t k = 0; k < kEmbedding; ++k)
            value += kInputWeights[j * kEmbedding + k] * frame[k];
        hidden[j] = silu(value);
    }
    std::array<float, kWidth> mix{};
    for (size_t j = 0; j < kWidth; ++j) {
        float value = kTemporalBias[j];
        for (size_t tap = 0; tap < kContext; ++tap) {
            const size_t ago = kContext - 1 - tap;
            if (ago <= index)
                value += kTemporalWeights[j * kContext + tap] * state.hidden[(index - ago) % kContext][j];
        }
        mix[j] = silu(hidden[j] + value);
    }
    std::array<float, kRoles> logits{};
    for (size_t j = 0; j < kRoles; ++j) {
        float value = kOutputBias[j];
        for (size_t k = 0; k < kWidth; ++k)
            value += kOutputWeights[j * kWidth + k] * mix[k];
        logits[j] = value;
    }
    auto& roles = state.frames[index % kFrames].roles;
    for (size_t j = 0; j < roles.size(); ++j)
        roles[j] = logits[j + 1] - logits[0];
    return logits;
}

void summarize_frames(const Decoder& state, const Path& full, float *means, float *maxima)
{
    const uint64_t end = state.frame + 1;
    const uint64_t count = end - full.first;
    uint64_t from = full.first;
    for (size_t quarter = 0; quarter < 4; ++quarter) {
        const uint64_t n = count / 4 + (quarter < count % 4);
        for (size_t role = 0; role < kRoles - 1; ++role) {
            float sum = 0.f;
            float maximum = -std::numeric_limits<float>::infinity();
            for (uint64_t i = from; i < from + n; ++i) {
                const float v = state.frames[i % kFrames].roles[role];
                sum += v;
                maximum = std::max(maximum, v);
            }
            means[quarter * 8 + role] = sum / static_cast<float>(n);
            maxima[quarter * 8 + role] = maximum;
        }
        from += n;
    }
}

float confirmation_score(const Decoder& state, const Path& full, float full_score, uint64_t due)
{
    const uint64_t end = state.frame + 1;
    const uint64_t count = end - full.first;
    std::array<float, 75> features{};
    summarize_frames(state, full, features.data(), features.data() + 32);
    const auto& last = state.frames[state.frame % kFrames].roles;
    std::copy(last.begin(), last.end(), features.begin() + 64);
    features[72] = full_score;
    features[73] = static_cast<float>(count * kFrameSamples) / 16000.f;
    features[74] = static_cast<float>(due - end * kFrameSamples) / 16000.f;
    float out = kStudentBias[0];
    for (size_t j = 0; j < features.size(); ++j)
        out += clamp((features[j] - kStudentMean[j]) / kStudentScale[j], -5.f, 5.f) * kStudentWeight[j];
    return out;
}

std::array<float, 4> role_margins(const std::array<float, kRoles>& logits, size_t first_role)
{
    std::array<float, 4> margins{};
    for (size_t role = 0; role < margins.size(); ++role) {
        const size_t target = first_role + role;
        float other = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < logits.size(); ++j)
            if (j != target)
                other = std::max(other, logits[j]);
        margins[role] = clamp(logits[target] - other, -14.f, 10.f);
    }
    return margins;
}

#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
void step_greeting(Decoder& state, const std::array<float, kRoles>& logits, uint64_t tick)
{
    auto& greeting = state.greeting;
    const auto margins = role_margins(logits, 1);
    const uint64_t frame = state.frame;
    const size_t slot = frame % kPaths;
    size_t before_third = 0, before_fourth = 0;
    const Path second = advance(greeting.paths[0], frame, margins[1]);
    const Path third = advance(greeting.paths[1], frame, margins[2], &before_third);
    const Path fourth = advance(greeting.paths[2], frame, margins[3], &before_fourth);
    const float onset = greeting.third_scores[before_fourth];
    greeting.paths[0][slot] = {margins[0], margins[0], frame};
    greeting.paths[1][slot] = second;
    greeting.paths[2][slot] = third;
    greeting.third_scores[slot] = greeting.second_scores[before_third];
    greeting.second_scores[slot] = second.total / 2.f;

    const uint64_t length = frame + 1 - fourth.first;
    const float score = fourth.total / 4.f + .35f * fourth.weak;
    const bool above = length >= 10 && length <= 39 && score > kGreetingNomination;
    const bool nominate = above && !greeting.above &&
        (!greeting.nominated || tick - greeting.last_proposal >= kMinSeparation);
    greeting.above = above;
    if (!nominate)
        return;
    greeting.nominated = true;
    greeting.last_proposal = tick;

    const uint64_t end = (frame + 1) * kFrameSamples;
    std::array<float, 77> features{score, onset, fourth.weak,
        static_cast<float>(length * kFrameSamples) / 16000.f, static_cast<float>(tick - end) / 16000.f};
    const auto& last = state.frames[frame % kFrames].roles;
    std::copy(last.begin(), last.end(), features.begin() + 5);
    summarize_frames(state, fourth, features.data() + 13, features.data() + 45);
    float confirmation = kGreetingBias;
    for (size_t j = 0; j < features.size(); ++j)
        confirmation += clamp((features[j] - kGreetingMean[j]) / kGreetingScale[j], -5.f, 5.f) * kGreetingWeight[j];
    if (confirmation > kGreetingThreshold)
        greeting.offer = {fourth.first * kFrameSamples, end, tick};
}
#endif

float step(Decoder& state, const float *frame, uint64_t tick, r1_k2_compact_offer *accepted)
{
    const auto logits = encode(state, frame);
#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
    step_greeting(state, logits, tick);
#endif
    const auto margins = role_margins(logits, 5);
    const uint64_t frame_index = state.frame;
    const Path second = advance(state.paths[0], frame_index, margins[1]);
    const Path third = advance(state.paths[1], frame_index, margins[2]);
    const Path fourth = advance(state.paths[2], frame_index, margins[3]);
    state.paths[0][frame_index % kPaths] = {margins[0], margins[0], frame_index};
    state.paths[1][frame_index % kPaths] = second;
    state.paths[2][frame_index % kPaths] = third;
    const uint64_t full_length = frame_index - fourth.first + 1;
    const float full_score = fourth.total / 4.f + .35f * fourth.weak;
    const bool above = full_length >= 10 && full_length <= 39 && full_score > kNominationThreshold;
    if (above && !state.full_active && (!state.nominated || tick - state.last_proposal >= kMinSeparation)) {
        state.nominated = true;
        state.last_proposal = tick;
        const bool has_prefix_cut = state.triggered && tick >= state.last_cut &&
            tick - state.last_cut >= kMinHistoryAge && tick - state.last_cut <= kMaxHistoryAge;
#ifdef R1_ADLA_RESEARCH_K2_COMPACT_PREFIX_PEAK
        const bool has_prefix_peak = std::any_of(state.prefix_scores.begin(), state.prefix_scores.end(), [tick](const PrefixScore& p) {
            return p.tick && tick >= p.tick && tick - p.tick >= kPrefixPeakMinAge &&
                tick - p.tick <= kPrefixPeakMaxAge && p.score > kPrefixPeakThreshold;
        });
#else
        constexpr bool has_prefix_peak = false;
#endif
        if (has_prefix_cut || has_prefix_peak) {
            const float score = confirmation_score(state, fourth, full_score, tick);
            if ((has_prefix_cut && score > kStudentThreshold) ||
                (has_prefix_peak && score > kPrefixPeakConfirmationThreshold))
                *accepted = {fourth.first * kFrameSamples, (frame_index + 1) * kFrameSamples, tick};
        }
    }
    state.full_active = above;
    ++state.frame;
    const uint64_t partial_length = frame_index - third.first + 1;
    return partial_length >= 6 && partial_length <= 29 ? third.total / 3.f + .35f * third.weak :
        -std::numeric_limits<float>::infinity();
}

void commit_prefix(Decoder& state, uint64_t tick, float maximum)
{
#ifdef R1_ADLA_RESEARCH_K2_COMPACT_PREFIX_PEAK
    state.prefix_scores[state.next_prefix_score] = {tick, maximum};
    state.next_prefix_score = (state.next_prefix_score + 1) % state.prefix_scores.size();
#endif
    const bool above = maximum > kPrefixThreshold;
    if (above && !state.partial_active && (!state.triggered || tick - state.last_trigger >= kMinSeparation)) {
        state.triggered = true;
        state.last_trigger = tick;
        state.last_cut = tick + kPrefixHoldSamples;
    }
    state.partial_active = above;
}
}  // namespace

struct r1_k2_compact {
    Decoder decoder{};
    uint64_t last_ready = 0;
    uint64_t pending_tick = 0;
    float partial = -std::numeric_limits<float>::infinity();
    r1_k2_compact_offer offer{};
    bool prefix_pending = false;
};

r1_k2_compact *r1_k2_compact_create(void)
{
    return new (std::nothrow) r1_k2_compact;
}

void r1_k2_compact_destroy(r1_k2_compact *state)
{
    delete state;
}

int r1_k2_compact_observe(r1_k2_compact *state, uint64_t ready, uint64_t packet_end,
                          int64_t first, const float *frames, int32_t count, int32_t dimension)
{
    constexpr uint64_t tick_samples = 320;
    if (!state || !frames || first < 0 || static_cast<uint64_t>(first) != state->decoder.frame ||
        count != 4 || dimension != static_cast<int32_t>(kEmbedding) || ready < state->last_ready ||
        ready > packet_end || ready > UINT64_MAX - (tick_samples - 1) - kPrefixHoldSamples)
        return -1;
    const uint64_t tick = std::min(packet_end, ((ready + tick_samples - 1) / tick_samples) * tick_samples);
    if (tick / kFrameSamples < state->decoder.frame + count ||
        (state->prefix_pending && tick < state->pending_tick))
        return -1;
    if (!std::all_of(frames, frames + count * kEmbedding, [](float value) { return std::isfinite(value); }))
        return -1;
    state->last_ready = ready;
    if (!state->prefix_pending || tick != state->pending_tick) {
        if (state->prefix_pending)
            commit_prefix(state->decoder, state->pending_tick, state->partial);
        state->pending_tick = tick;
        state->prefix_pending = true;
        state->partial = -std::numeric_limits<float>::infinity();
    }
    for (int32_t row = 0; row < count; ++row)
        state->partial = std::max(state->partial, step(state->decoder, frames + row * kEmbedding, tick, &state->offer));
    return 0;
}

int r1_k2_compact_take(r1_k2_compact *state, uint64_t available, int packet_complete,
                       r1_k2_compact_offer *offer)
{
    if (!state || !offer)
        return -1;
    if (packet_complete && state->prefix_pending && state->pending_tick <= available) {
        commit_prefix(state->decoder, state->pending_tick, state->partial);
        state->prefix_pending = false;
    }
    if (!state->offer.ready || state->offer.ready > available)
        return 0;
    *offer = state->offer;
    state->offer = {};
    return 1;
}

#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
int r1_k2_compact_take_greeting(r1_k2_compact *state, uint64_t available, r1_k2_compact_offer *offer)
{
    if (!state || !offer)
        return -1;
    auto& pending = state->decoder.greeting.offer;
    if (!pending.ready || pending.ready > available)
        return 0;
    *offer = pending;
    pending = {};
    return 1;
}
#endif
