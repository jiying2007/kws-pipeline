#define _POSIX_C_SOURCE 200809L
#include "r1_sherpa_pcm.h"
#include "r1_terminal_pcm.h"
#ifdef R1_ADLA_RESEARCH_K2_COMPACT
#include "r1_k2_compact.h"
#endif

#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef R1_ADLA_RESEARCH_K2_LEXICAL_FRESH_MAX_AGE_SAMPLES
#define R1_ADLA_RESEARCH_K2_LEXICAL_FRESH_MAX_AGE_SAMPLES 3200
#endif

enum { kFeedSamples = 160 };

typedef struct {
    r1_terminal_pcm scorer;
    int16_t history[R1_TERMINAL_PCM_MAX], window[R1_TERMINAL_PCM_MAX];
} terminal_state;

struct r1_sherpa_pcm {
    const SherpaOnnxKeywordSpotter *spotter;
    const SherpaOnnxOnlineStream *stream;
    r1_sherpa_review *review;
    terminal_state *terminal;
    r1_sherpa_pcm_event_fn callback;
    void *user;
    uint64_t segment, origin, delivered, next, previous_end;
    char previous_tag[3];
#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
    struct { uint64_t start, end; } batch_k2[3];
    unsigned batch_k2_used;
#endif
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
    uint64_t accepted_greeting_end, rejected_greeting_ready;
    r1_sherpa_proposal rejected_greeting;
#endif
    unsigned char pending[2 * kFeedSamples];
    size_t used;
    int failed, finished;
    r1_sherpa_pcm_stats stats;
};

static double milliseconds(void)
{
    struct timespec t;
    return clock_gettime(CLOCK_MONOTONIC, &t) ? 0.0 : t.tv_sec * 1000.0 + t.tv_nsec * 1e-6;
}

const SherpaOnnxKeywordSpotter *r1_sherpa_pcm_create_spotter(const char *encoder,
    const char *decoder, const char *joiner, const char *tokens)
{
    static const char keywords[] =
        "n ǐ h ǎo x iǎo w ō @k1\n"
        "x iǎo w ō x iǎo w ō @k2\n"
        "n í h ǎo x iǎo w ō @s1\n"
        "n í h áo x iǎo w ō @s2\n";
    if (!encoder || !decoder || !joiner || !tokens)
        return NULL;
    SherpaOnnxKeywordSpotterConfig config = {0};
    config.feat_config.sample_rate = 16000;
    config.feat_config.feature_dim = 80;
    config.model_config.transducer.encoder = encoder;
    config.model_config.transducer.decoder = decoder;
    config.model_config.transducer.joiner = joiner;
    config.model_config.tokens = tokens;
    config.model_config.model_type = "zipformer2";
    config.model_config.provider = "cpu";
    config.model_config.num_threads = 1;
    config.keywords_buf = keywords;
    config.keywords_buf_size = sizeof keywords - 1;
    config.keywords_score = 1.f;
    config.keywords_threshold = .25f;
    config.max_active_paths = 16;
    config.num_trailing_blanks = -1;
    return SherpaOnnxCreateKeywordSpotter(&config);
}

r1_sherpa_pcm *r1_sherpa_pcm_create(const SherpaOnnxKeywordSpotter *spotter,
    int terminal_pcm, r1_sherpa_pcm_event_fn callback, void *user)
{
    if (!spotter || !callback)
        return NULL;
    r1_sherpa_pcm *pcm = calloc(1, sizeof *pcm);
    if (!pcm)
        return NULL;
    pcm->spotter = spotter;
    pcm->callback = callback;
    pcm->user = user;
    if (terminal_pcm) {
        pcm->terminal = malloc(sizeof *pcm->terminal);
        if (!pcm->terminal) {
            free(pcm);
            return NULL;
        }
        r1_terminal_pcm_init(&pcm->terminal->scorer);
    }
    return pcm;
}

void r1_sherpa_pcm_destroy(r1_sherpa_pcm *pcm)
{
    if (!pcm)
        return;
    r1_sherpa_review_destroy(pcm->review);
    if (pcm->stream)
        SherpaOnnxDestroyOnlineStream(pcm->stream);
    free(pcm->terminal);
    free(pcm);
}

static int begin_segment(r1_sherpa_pcm *pcm, const r1_adla_capture_span *span)
{
    const SherpaOnnxOnlineStream *stream = SherpaOnnxCreateKeywordStream(pcm->spotter);
    r1_sherpa_review *review = r1_sherpa_review_create(pcm->spotter, stream);
#ifdef R1_ADLA_RESEARCH_K2_COMPACT
    if (review && r1_sherpa_review_enable_compact(review)) {
        r1_sherpa_review_destroy(review);
        review = NULL;
    }
#endif
    if (!review) {
        if (stream)
            SherpaOnnxDestroyOnlineStream(stream);
        return -1;
    }
    r1_sherpa_review_destroy(pcm->review);
    if (pcm->stream)
        SherpaOnnxDestroyOnlineStream(pcm->stream);
    pcm->stream = stream;
    pcm->review = review;
    pcm->segment = span->segment;
    pcm->origin = pcm->next = span->segment_origin;
    pcm->used = pcm->delivered = pcm->previous_end = 0;
    pcm->previous_tag[0] = '\0';
#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
    pcm->batch_k2_used = 0;
#endif
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
    pcm->accepted_greeting_end = pcm->rejected_greeting_ready = 0;
#endif
    pcm->failed = 0;
    return 0;
}

static int terminal_score(r1_sherpa_pcm *pcm, const r1_sherpa_proposal *proposal, float *score)
{
    uint64_t offset = proposal->start_sample > R1_SHERPA_REVIEW_PREROLL_SAMPLES ?
        proposal->start_sample - R1_SHERPA_REVIEW_PREROLL_SAMPLES : 0;
    uint64_t length = pcm->delivered - offset;
    if (length > R1_TERMINAL_PCM_MAX)
        return 0;
    terminal_state *state = pcm->terminal;
    for (size_t i = 0; i < length; ++i)
        state->window[i] = state->history[(offset + i) % R1_TERMINAL_PCM_MAX];
    return r1_terminal_pcm_score(&state->scorer, state->window, (size_t)length,
        (size_t)(proposal->end_sample - offset), score);
}

#ifdef R1_ADLA_RESEARCH_SHERPA_K1_NEAR
static int confirm_greeting_near(r1_sherpa_pcm *pcm, const r1_sherpa_proposal *proposal)
{
    for (int offset = -1280; offset <= 1280; offset += 640) {
        if (!offset)
            continue;
        const int64_t end = (int64_t)proposal->end_sample + offset;
        if (end <= (int64_t)proposal->start_sample || end > (int64_t)pcm->delivered)
            return 0;
        r1_sherpa_proposal view = *proposal;
        view.end_sample = (uint64_t)end;
        float score;
        if (!terminal_score(pcm, &view, &score) || score >= 0.f)
            return 0;
    }
    return 1;
}
#endif

static int publish(r1_sherpa_pcm *pcm, const r1_sherpa_pcm_event *event)
{
#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
    if (event->word == 2 && event->decision == R1_REVIEW_ACCEPT &&
        pcm->batch_k2_used < sizeof(pcm->batch_k2) / sizeof(pcm->batch_k2[0])) {
        pcm->batch_k2[pcm->batch_k2_used].start = event->start_sample;
        pcm->batch_k2[pcm->batch_k2_used++].end = event->end_sample;
    }
#endif
    return pcm->callback(pcm->user, event);
}

#ifdef R1_ADLA_RESEARCH_SHERPA_K1_WU_VETO
static int greeting_wu_veto(r1_sherpa_pcm *pcm, const r1_sherpa_pcm_event *event)
{
    return event->word == 1 && event->decision == R1_REVIEW_ACCEPT &&
        r1_sherpa_review_greeting_wu_veto(pcm->review, event->start_sample - pcm->origin,
            event->end_sample - pcm->origin, event->ready_sample - pcm->origin);
}
#endif

static int review_result(r1_sherpa_pcm *pcm, const SherpaOnnxKeywordResult *raw, double decode_ms)
{
    r1_sherpa_proposal p;
    int found = r1_sherpa_review_proposal(raw, pcm->delivered, &p);
    if (found <= 0)
        return found;
    if (p.end_sample == pcm->previous_end && !strcmp(raw->keyword, pcm->previous_tag))
        return 0;
    r1_sherpa_pcm_event e = {.segment = pcm->segment, .start_sample = pcm->origin + p.start_sample,
        .end_sample = pcm->origin + p.end_sample, .ready_sample = pcm->origin + pcm->delivered,
        .word = p.word, .decode_ms = decode_ms, .score = {-1.0, 0}};
    memcpy(e.tag, raw->keyword, sizeof e.tag);
    double before = milliseconds();
    e.decision = r1_sherpa_review_score(pcm->review, p.word, p.sandhi,
        p.start_sample, p.end_sample, pcm->delivered, &e.score);
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
    /* A terminal PCM veto must not be turned into a retry. */
    if (p.word == 1 && e.decision == R1_REVIEW_REJECT) {
        pcm->rejected_greeting_ready = pcm->delivered;
        pcm->rejected_greeting = p;
    }
#endif
    if (pcm->terminal && e.decision == R1_REVIEW_ACCEPT && p.word == 1) {
        e.has_terminal = terminal_score(pcm, &p, &e.terminal);
        if (e.has_terminal) {
            int veto = e.terminal < R1_TERMINAL_PCM_V59_CUTOFF;
#ifdef R1_ADLA_RESEARCH_SHERPA_K1_NEAR
            if (!veto && e.terminal < 0.f && r1_sherpa_review_greeting_near_wins(pcm->review))
                veto = confirm_greeting_near(pcm, &p);
#endif
            if (veto)
                e.decision = R1_REVIEW_REJECT;
        }
    }
#ifdef R1_ADLA_RESEARCH_SHERPA_K1_WU_VETO
    if (greeting_wu_veto(pcm, &e))
        e.decision = R1_REVIEW_REJECT;
#endif
    e.review_ms = milliseconds() - before;
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
    if (p.word == 1 && e.decision == R1_REVIEW_ACCEPT)
        pcm->accepted_greeting_end = p.end_sample;
#endif
    pcm->previous_end = p.end_sample;
    memcpy(pcm->previous_tag, e.tag, sizeof e.tag);
    ++pcm->stats.candidates;
    pcm->stats.accepted += e.decision == R1_REVIEW_ACCEPT;
    pcm->stats.review_ms += e.review_ms;
    int failed = publish(pcm, &e);
    return failed || e.decision == R1_REVIEW_INVALID ? -1 : 0;
}

#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
enum { kEchoWindow = 960, kEchoMinLag = 6400, kEchoMaxLag = 19200, kEchoExtent = 3360 };

static int coherent_copy(const int16_t *now, const int16_t *prior, unsigned stride, double floor)
{
    double x = 0, y = 0, xx = 0, yy = 0, xy = 0;
    const unsigned count = kEchoWindow / stride;
    for (unsigned i = 0; i < kEchoWindow; i += stride) {
        const double a = now[i], b = prior[i];
        x += a;
        y += b;
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    const double vx = xx - x * x / count;
    const double vy = yy - y * y / count;
    const double cov = xy - x * y / count;
    return vx >= 55.0 * 55 * count && vy >= 55.0 * 55 * count &&
        cov >= .15 * vy && cov <= .68 * vy && cov * cov >= floor * floor * vx * vy;
}

static double pcm_window_variance(const terminal_state *terminal, uint64_t start, unsigned length, unsigned stride)
{
    double sum = 0, square = 0;
    for (uint64_t i = start; i < start + length; i += stride) {
        const double value = terminal->history[i % R1_TERMINAL_PCM_MAX];
        sum += value;
        square += value * value;
    }
    const unsigned count = length / stride;
    return (square - sum * sum / count) / count;
}

static uint64_t active_echo_end(const terminal_state *terminal, const r1_sherpa_proposal *p)
{
    enum { kAlignStep = 480, kAlignSteps = 25 };
    double energy[kAlignSteps], peak = 0;
    unsigned count = 0;
    for (uint64_t end = p->end_sample; count < kAlignSteps && end >= p->start_sample + kEchoExtent;
         end -= kAlignStep) {
        energy[count] = pcm_window_variance(terminal, end - kEchoWindow, kEchoWindow, 4);
        if (energy[count] > peak)
            peak = energy[count];
        ++count;
    }
    for (unsigned i = 0; i < count; ++i) {
        if (energy[i] >= .45 * .45 * peak && energy[i] >= 55.0 * 55)
            return p->end_sample - i * kAlignStep;
    }
    return 0;
}

#ifdef R1_ADLA_RESEARCH_REPEAT_FALLBACK
static int quiet_tail(const void *opaque, const r1_sherpa_proposal *proposal)
{
    enum { kBlock = 160, kTail = 960, kReference = 3200 };
    const r1_sherpa_pcm *pcm = opaque;
    const uint64_t end = proposal->end_sample;
    if (!pcm->terminal || end > pcm->delivered || pcm->delivered - end < kTail ||
        end < kReference || pcm->delivered - (end - kReference) > R1_TERMINAL_PCM_MAX)
        return 0;

    double peak = 0;
    for (uint64_t pos = end - kReference; pos < end; pos += kBlock) {
        const double level = pcm_window_variance(pcm->terminal, pos, kBlock, 1);
        if (level > peak)
            peak = level;
    }
    const double relative = .095 * .095 * peak;
    const double limit = relative > 55.0 * 55 ? relative : 55.0 * 55;
    for (unsigned i = 0; i < kTail; i += kBlock) {
        if (pcm_window_variance(pcm->terminal, end + i, kBlock, 1) > limit)
            return 0;
    }
    return 1;
}
#endif

static unsigned quiet_break(const r1_sherpa_pcm *pcm,
    const uint64_t token_samples[R1_REVIEW_TOKENS_PER_PATH])
{
    enum { kGapMinSamples = 7680, kQuietBlocks = 24, kBlock = 160 };
    const uint64_t first = token_samples[0], last = token_samples[R1_REVIEW_TOKENS_PER_PATH - 1];
    if (!pcm->terminal || last > pcm->delivered || pcm->delivered - first > R1_TERMINAL_PCM_MAX)
        return 0;
    unsigned long_gaps = 0;
    for (unsigned i = 0; i + 1 < R1_REVIEW_TOKENS_PER_PATH; ++i) {
        if (i != 3 && token_samples[i + 1] - token_samples[i] >= kGapMinSamples)
            long_gaps |= 1U << i;
    }
    if (!long_gaps)
        return 0;
    double peak = 0;
    for (uint64_t pos = first; pos + kBlock <= last; pos += kBlock) {
        const double level = pcm_window_variance(pcm->terminal, pos, kBlock, 1);
        if (level > peak)
            peak = level;
    }
    const double relative = .095 * .095 * peak;
    const double limit = relative > 55.0 * 55 ? relative : 55.0 * 55;
    for (unsigned i = 0; i + 1 < R1_REVIEW_TOKENS_PER_PATH; ++i) {
        const uint64_t a = token_samples[i], b = token_samples[i + 1];
        if (!(long_gaps & (1U << i)))
            continue;
        unsigned quiet = 0;
        for (uint64_t pos = a; pos + kBlock <= b; pos += kBlock) {
            double level = pcm_window_variance(pcm->terminal, pos, kBlock, 1);
            quiet = level <= limit ? quiet + 1 : 0;
            if (quiet == kQuietBlocks)
                return i + 1;
        }
    }
    return 0;
}

static unsigned copied_tail(r1_sherpa_pcm *pcm, const r1_sherpa_proposal *p)
{
    if (!pcm->terminal || p->end_sample - p->start_sample < kEchoExtent || p->end_sample > pcm->delivered ||
        p->end_sample < kEchoExtent + kEchoMinLag)
        return 0;
    const uint64_t end = active_echo_end(pcm->terminal, p);
    if (end < kEchoExtent + kEchoMinLag)
        return 0;
    const uint64_t earliest = end - kEchoExtent;
    const unsigned max_lag = earliest < kEchoMaxLag ? (unsigned)earliest : kEchoMaxLag;
    const uint64_t first = earliest - max_lag;
    if (pcm->delivered - first > R1_TERMINAL_PCM_MAX)
        return 0;
    int16_t *window = pcm->terminal->window;
    for (uint64_t i = first; i < end; ++i)
        window[i - first] = pcm->terminal->history[i % R1_TERMINAL_PCM_MAX];
    const int16_t *early = window + max_lag;
    const int16_t *late = early + kEchoExtent - kEchoWindow;
    for (unsigned lag = kEchoMinLag; lag <= max_lag; ++lag) {
        if (coherent_copy(late, late - lag, 20, .62) &&
            coherent_copy(early, early - lag, 4, .85) &&
            coherent_copy(late - 960, late - 960 - lag, 4, .76) &&
            coherent_copy(late - 480, late - 480 - lag, 4, .76) &&
            coherent_copy(late, late - lag, 4, .76)) {
            return lag;
        }
    }
    return 0;
}

#endif

#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
static int greeting_terminal(void *context, const r1_sherpa_proposal *offer, float *score)
{
    r1_sherpa_pcm *pcm = context;
    return pcm->terminal && terminal_score(pcm, offer, score);
}

static int rescan_greeting(r1_sherpa_pcm *pcm)
{
    if (!pcm->terminal || pcm->rejected_greeting_ready != pcm->delivered)
        return 0;
    pcm->rejected_greeting_ready = 0;
    r1_sherpa_proposal offer;
    r1_sherpa_review_result score;
    const double before = milliseconds();
    const int kind = r1_sherpa_review_rescan_greeting(pcm->review, pcm->delivered,
        &offer, &score, greeting_terminal, pcm);
    const double review_ms = milliseconds() - before;
    pcm->stats.review_ms += review_ms;
    if (kind <= 0)
        return kind;

    const r1_sherpa_proposal *anchor = &pcm->rejected_greeting;
    const uint64_t start = offer.start_sample > anchor->start_sample ? offer.start_sample : anchor->start_sample;
    const uint64_t end = offer.end_sample < anchor->end_sample ? offer.end_sample : anchor->end_sample;
    const uint64_t anchor_span = anchor->end_sample - anchor->start_sample;
    const uint64_t offer_span = offer.end_sample - offer.start_sample;
    const uint64_t larger = anchor_span > offer_span ? anchor_span : offer_span;
    float terminal;
    if (start >= end || end - start < (larger + 1) / 2 ||
        (pcm->accepted_greeting_end && offer.end_sample <= pcm->accepted_greeting_end + 1920) ||
        !greeting_terminal(pcm, &offer, &terminal) || terminal < (kind == 2 ? 0.f : .20f))
        return 0;

    r1_sherpa_pcm_event event = {.segment = pcm->segment, .word = 1, .tag = "k1",
        .start_sample = pcm->origin + offer.start_sample, .end_sample = pcm->origin + offer.end_sample,
        .ready_sample = pcm->origin + pcm->delivered, .score = score, .review_ms = review_ms,
        .decision = R1_REVIEW_ACCEPT, .has_terminal = 1, .terminal = terminal};
#ifdef R1_ADLA_RESEARCH_SHERPA_K1_WU_VETO
    if (greeting_wu_veto(pcm, &event))
        return 0;
#endif
    pcm->accepted_greeting_end = offer.end_sample;
    ++pcm->stats.candidates;
    ++pcm->stats.accepted;
    return pcm->callback(pcm->user, &event) ? -1 : 0;
}
#endif

#ifdef R1_ADLA_RESEARCH_K2_LEXICAL
static int read_lexical(r1_sherpa_pcm *pcm, r1_sherpa_pcm_event *event)
{
    r1_sherpa_proposal proposal;
    const double start = milliseconds();
    const int result = r1_sherpa_review_lexical_repeat(pcm->review, &proposal);
    const double elapsed = milliseconds() - start;
    pcm->stats.review_ms += elapsed;
    if (result > 0) {
        *event = (r1_sherpa_pcm_event){.segment = pcm->segment, .word = 2, .tag = "k2",
            .start_sample = pcm->origin + proposal.start_sample, .end_sample = pcm->origin + proposal.end_sample,
            .ready_sample = pcm->origin + pcm->delivered, .review_ms = elapsed,
            .decision = R1_REVIEW_ACCEPT, .lexical_repeat = 1};
#ifdef R1_ADLA_RESEARCH_K2_VOWEL_ANTECEDENT
        if (r1_sherpa_review_lexical_tail_supported(pcm->review, proposal.end_sample))
            event->lexical_repeat |= R1_SHERPA_LEXICAL_TAIL_SUPPORTED;
#endif
    }
    return result;
}

static int publish_lexical(r1_sherpa_pcm *pcm, const r1_sherpa_pcm_event *event)
{
    ++pcm->stats.candidates;
    ++pcm->stats.accepted;
    return publish(pcm, event) ? -1 : 0;
}
#endif

#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
static int same_shadow_boundary(uint64_t first, uint64_t second)
{
    enum { kEncoderFrameSamples = 640 };
    return (first >= second ? first - second : second - first) <= kEncoderFrameSamples;
}

static int publish_shadow(r1_sherpa_pcm *pcm)
{
    enum { kMinShadowSpan = 9600, kMaxShadowSpan = 16000, kMaxShadowAge = 4800 };
    r1_sherpa_proposal proposal;
    if (!r1_sherpa_review_shadow(pcm->review, &proposal))
        return 0;
    const uint64_t span = proposal.end_sample - proposal.start_sample;
    if (span < kMinShadowSpan || span > kMaxShadowSpan || pcm->delivered - proposal.end_sample > kMaxShadowAge)
        return 0;

    const uint64_t start = pcm->origin + proposal.start_sample;
    const uint64_t end = pcm->origin + proposal.end_sample;
    for (unsigned i = 0; i < pcm->batch_k2_used; ++i)
        if (same_shadow_boundary(pcm->batch_k2[i].start, start) &&
            same_shadow_boundary(pcm->batch_k2[i].end, end))
            return 0;

    const double before = milliseconds();
    r1_sherpa_pcm_event event = {.segment = pcm->segment, .word = 2, .tag = "k2",
        .start_sample = start, .end_sample = end, .ready_sample = pcm->origin + pcm->delivered};
    event.decision = r1_sherpa_review_score(pcm->review, 2, 0, proposal.start_sample,
        proposal.end_sample, pcm->delivered, &event.score);
    event.review_ms = milliseconds() - before;
    pcm->stats.review_ms += event.review_ms;
    if (event.decision == R1_REVIEW_INVALID)
        return -1;
    if (event.decision != R1_REVIEW_ACCEPT || event.score.probability < .60)
        return 0;
    ++pcm->stats.candidates;
    ++pcm->stats.accepted;
    return publish(pcm, &event) ? -1 : 0;
}
#endif

#ifdef R1_ADLA_RESEARCH_K2_COMPACT
static int publish_compact_offer(r1_sherpa_pcm *pcm, const r1_k2_compact_offer *offer, unsigned word)
{
    r1_sherpa_pcm_event event = {
        .segment = pcm->segment, .word = word, .tag = "cp",
        .start_sample = pcm->origin + offer->start, .end_sample = pcm->origin + offer->end,
        .ready_sample = pcm->origin + offer->ready, .decision = R1_REVIEW_ACCEPT,
    };
    if (word == 1)
        event.tag[1] = '1';
#ifdef R1_ADLA_RESEARCH_SHERPA_K1_WU_VETO
    if (greeting_wu_veto(pcm, &event))
        return 0;
#endif
    ++pcm->stats.candidates;
    ++pcm->stats.accepted;
    return pcm->callback(pcm->user, &event) ? -1 : 0;
}

static int publish_compact(r1_sherpa_pcm *pcm, int packet_complete)
{
    r1_k2_compact_offer repeat;
    const uint64_t available = packet_complete ? pcm->next - pcm->origin : pcm->delivered;
    const int rc = r1_sherpa_review_take_compact(pcm->review, available, packet_complete, &repeat);
    if (rc < 0)
        return rc;
#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
    r1_k2_compact_offer greeting;
    const int greeting_rc = r1_sherpa_review_take_greeting(pcm->review, available, &greeting);
    if (greeting_rc < 0)
        return greeting_rc;
    if (greeting_rc && (!rc || greeting.end <= repeat.end)) {
        if (publish_compact_offer(pcm, &greeting, 1))
            return -1;
        return rc ? publish_compact_offer(pcm, &repeat, 2) : 0;
    }
    if (rc && publish_compact_offer(pcm, &repeat, 2))
        return -1;
    return greeting_rc ? publish_compact_offer(pcm, &greeting, 1) : 0;
#else
    return rc ? publish_compact_offer(pcm, &repeat, 2) : 0;
#endif
}
#endif

static int submit(r1_sherpa_pcm *pcm)
{
#ifdef R1_ADLA_RESEARCH_K2_COMPACT
    if (publish_compact(pcm, 0))
        return -1;
#endif
    float samples[kFeedSamples];
    size_t count = pcm->used / 2;
    for (size_t i = 0; i < count; ++i) {
        unsigned value = pcm->pending[2 * i] | ((unsigned)pcm->pending[2 * i + 1] << 8);
        int sample = value >= 32768 ? (int)value - 65536 : (int)value;
        samples[i] = sample / 32768.f;
        if (pcm->terminal)
            pcm->terminal->history[(pcm->delivered + i) % R1_TERMINAL_PCM_MAX] = (int16_t)sample;
    }
    pcm->delivered += count;
    pcm->used = 0;
    SherpaOnnxOnlineStreamAcceptWaveform(pcm->stream, 16000, samples, (int32_t)count);
    for (;;) {
        double before = milliseconds();
        int outcome = r1_sherpa_review_decode(pcm->review, pcm->delivered);
        double elapsed = milliseconds() - before;
        pcm->stats.decode_ms += elapsed;
        if (outcome <= 0)
            return outcome;
        ++pcm->stats.decoded;
#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
        pcm->batch_k2_used = 0;
#endif
        const SherpaOnnxKeywordResult *result = SherpaOnnxGetKeywordResult(pcm->spotter, pcm->stream);
        if (!result)
            return -1;
        int failed = review_result(pcm, result, elapsed);
        SherpaOnnxDestroyKeywordResult(result);
        if (failed)
            return -1;
#ifdef R1_ADLA_RESEARCH_K2_LEXICAL
        r1_sherpa_pcm_event lexical;
        int lexical_result;
        int lexical_published = 0;
#ifdef R1_ADLA_RESEARCH_K2_LEXICAL_FRESH_FIRST
        enum { kEarlyMinSpan = 9600, kEarlyMaxAge = R1_ADLA_RESEARCH_K2_LEXICAL_FRESH_MAX_AGE_SAMPLES };
        lexical_result = read_lexical(pcm, &lexical);
        if (lexical_result < 0)
            return -1;
        if (lexical_result && lexical.end_sample - lexical.start_sample >= kEarlyMinSpan &&
            lexical.ready_sample - lexical.end_sample <= kEarlyMaxAge) {
            if (publish_lexical(pcm, &lexical))
                return -1;
            lexical_published = 1;
        }
#endif
#endif
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
        r1_sherpa_proposal proposal;
        r1_sherpa_review_result score;
        uint64_t tokens[R1_REVIEW_TOKENS_PER_PATH];
        before = milliseconds();
#ifdef R1_ADLA_RESEARCH_REPEAT_FALLBACK
        int proposed = r1_sherpa_review_repeat_with_tail_check(pcm->review, pcm->delivered,
            &proposal, &score, tokens, quiet_tail, pcm);
#else
        int proposed = r1_sherpa_review_repeat(pcm->review, pcm->delivered, &proposal, &score, tokens);
#endif
        if (proposed < 0)
            return -1;
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
        const int short_repeat = proposed == R1_SHERPA_SHORT_REPEAT;
#endif
        unsigned middle_limit = 4480;
#ifdef R1_ADLA_RESEARCH_REPEAT_MIDGAP
        if (proposed == R1_SHERPA_REPEAT_MIDGAP)
            middle_limit = 5120;
#endif
        proposed = proposed && !quiet_break(pcm, tokens) && !copied_tail(pcm, &proposal);
        if (proposed && score.probability < .95) {
            for (unsigned i = 0; i + 1 < R1_REVIEW_TOKENS_PER_PATH; ++i) {
                const unsigned limit = i == 3 ? middle_limit : 7040;
                if (tokens[i + 1] - tokens[i] > limit) {
                    proposed = 0;
                    break;
                }
            }
        }
        double scan_ms = milliseconds() - before;
        pcm->stats.review_ms += scan_ms;
        if (proposed) {
            r1_sherpa_pcm_event event = {.segment = pcm->segment, .word = 2, .tag = "k2",
                .start_sample = pcm->origin + proposal.start_sample, .end_sample = pcm->origin + proposal.end_sample,
                .ready_sample = pcm->origin + pcm->delivered, .score = score, .review_ms = scan_ms,
                .decision = R1_REVIEW_ACCEPT, .relaxed_repeat = score.probability < .80};
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
            event.short_repeat = short_repeat;
#endif
            ++pcm->stats.candidates;
            ++pcm->stats.accepted;
            if (publish(pcm, &event))
                return -1;
        }
#endif
#ifdef R1_ADLA_RESEARCH_K2_LEXICAL
#ifndef R1_ADLA_RESEARCH_K2_LEXICAL_FRESH_FIRST
        lexical_result = read_lexical(pcm, &lexical);
        if (lexical_result < 0)
            return -1;
#endif
        if (lexical_result && !lexical_published && publish_lexical(pcm, &lexical))
            return -1;
#endif
#ifdef R1_ADLA_RESEARCH_GREETING_RESCAN
        if (rescan_greeting(pcm))
            return -1;
#endif
#ifdef R1_ADLA_RESEARCH_K2_SHARED_SHADOW
        if (publish_shadow(pcm))
            return -1;
#endif
    }
}

int r1_sherpa_pcm_push(r1_sherpa_pcm *pcm, const r1_adla_capture_span *span,
    const void *bytes, size_t count)
{
    if (!pcm || !span || !bytes || !count || (count & 1) || pcm->finished ||
        span->segment_origin > span->first_sample || span->first_sample >= span->end_sample ||
        span->end_sample - span->first_sample != count / 2)
        return -1;
    if (!pcm->stream || span->segment > pcm->segment) {
        if (span->first_sample != span->segment_origin ||
            (pcm->stream && span->first_sample < pcm->next) || begin_segment(pcm, span))
            return -1;
    } else if (pcm->failed || span->segment != pcm->segment || span->segment_origin != pcm->origin ||
               span->first_sample != pcm->next) {
        return -1;
    }
    pcm->next = span->end_sample;
#ifdef R1_ADLA_RESEARCH_K2_COMPACT
    r1_sherpa_review_compact_packet(pcm->review, pcm->next - pcm->origin);
#endif
    const unsigned char *source = bytes;
    while (count) {
        size_t take = sizeof pcm->pending - pcm->used;
        if (take > count)
            take = count;
        memcpy(pcm->pending + pcm->used, source, take);
        pcm->used += take;
        source += take;
        count -= take;
        if (pcm->used == sizeof pcm->pending && submit(pcm)) {
            pcm->failed = 1;
            return -1;
        }
    }
#ifdef R1_ADLA_RESEARCH_K2_COMPACT
    if (publish_compact(pcm, 1)) {
        pcm->failed = 1;
        return -1;
    }
#endif
    return 0;
}

int r1_sherpa_pcm_finish(r1_sherpa_pcm *pcm)
{
    if (!pcm || pcm->failed)
        return -1;
    if (!pcm->finished && pcm->used && submit(pcm)) {
        pcm->failed = 1;
        return -1;
    }
    pcm->finished = 1;
#ifdef R1_ADLA_RESEARCH_K2_COMPACT
    if (pcm->review && publish_compact(pcm, 1)) {
        pcm->failed = 1;
        return -1;
    }
#endif
    return 0;
}

r1_sherpa_pcm_stats r1_sherpa_pcm_get_stats(const r1_sherpa_pcm *pcm)
{
    return pcm ? pcm->stats : (r1_sherpa_pcm_stats){0};
}
