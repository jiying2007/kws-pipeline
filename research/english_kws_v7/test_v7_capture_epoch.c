#include "v7_capture_epoch.h"

#include <float.h>
#include <stdio.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "capture epoch %s:%d: %s\n", __func__, __LINE__, #c); return 1; } } while (0)
#define PREFIX 863u
#define SUFFIX 6400u
#define MAX_FRAMES 96u

typedef struct {
    uint64_t epoch, frame, clock;
    float logits[4];
    en_v7_ctc_scored_event event;
} observation;

typedef struct {
    size_t n;
    unsigned overflow;
    observation rows[MAX_FRAMES];
} trace;

static en_v7_kws_model model;
static uint8_t pack[EN_V7_KWS_PACK_BYTES];
static en_v7_capture_epoch capture, oracle;
static en_v7_kws_scored_stream low_level;
static const en_v7_ctc_scored_parameters parameters = {3u, 20u, 16000u, 0.5, 0.0};
static int16_t prefix[PREFIX], suffix[SUFFIX], phrase[3072u], terminal[1024u];
static int16_t bad_pcm[2048u];

static void write32(size_t off, uint32_t x)
{
    for (unsigned i = 0u; i < 4u; ++i) pack[off + i] = (uint8_t)(x >> (8u * i));
}

static void writef(size_t index, float x)
{
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    write32(16u + index * 4u, bits);
}

static int fixture(unsigned id)
{
    const size_t hidden = EN_V7_KWS_HIDDEN, mels = EN_V7_KWS_MELS;
    const size_t block0 = mels * hidden + hidden;
    const size_t output = EN_V7_KWS_PARAMS - (hidden * 4u + 4u);
    const float center[] = {0.0f, 0.8f, 3.1f, 6.5f};
    uint32_t generator = 41u + id;
    memset(pack, 0, sizeof(pack));
    memcpy(pack, "KWSV7C01", 8u);
    write32(8u, 1u);
    write32(12u, EN_V7_KWS_FLOATS);
    /* One Mel->hidden path; add an oldest-projection tap so fresh-suffix
     * logit parity actually tests clearing FSMN history. These are fixture
     * weights, not a trained wake word or calibrated operating point.
     */
    for (unsigned i = 0u; i < 4u; ++i) writef(i * mels, 1.0f);
    for (unsigned i = 1u; i < 4u; ++i) writef(mels * hidden + i, -center[i]);
    writef(block0, 1.0f);
    writef(block0 + hidden * hidden + hidden, 0.125f);
    /* Piecewise-linear token peaks. Penalize absent tokens even when the
     * terminal token has high scores: monotone increasing token logits
     * alone let a pure terminal fixture pass the scored CTC completion rule. */
    for (unsigned i = 1u; i < 4u; ++i) {
        writef(output + hidden * i, 100.0f);
        writef(output + hidden * i + i, -200.0f);
        writef(output + 4u * hidden + i, 55.0f - 100.0f * center[i]);
    }
    for (size_t i = 0u; i < EN_V7_KWS_MEL_WEIGHTS; ++i)
        writef(EN_V7_KWS_PARAMS + i, 0.01f);
    for (size_t i = 0u; i < EN_V7_KWS_MELS; ++i)
        writef(EN_V7_KWS_PARAMS + EN_V7_KWS_MEL_WEIGHTS + EN_V7_KWS_MELS + i, 1.0f);
    for (size_t i = 0u; i < PREFIX; ++i) prefix[i] = id == 1u ? 23000 : -25000;
    for (size_t i = 0u; i < SUFFIX; ++i) {
        generator = generator * UINT32_C(1664525) + UINT32_C(1013904223);
        suffix[i] = (int16_t)((int32_t)(generator >> 18u) - 8192);
    }
    for (size_t i = 0u; i < 1024u; ++i) {
        phrase[i] = 1500;
        phrase[i + 1024u] = 6000;
        phrase[i + 2048u] = 30000;
        terminal[i] = 30000;
    }
    return en_v7_kws_model_load(&model, pack, sizeof(pack), id);
}

static void record(void *user, uint64_t epoch, const float logits[4], uint64_t frame,
                   uint64_t clock, const en_v7_ctc_scored_event *event)
{
    trace *t = user;
    observation *row;
    if (t->n == MAX_FRAMES) { t->overflow = 1u; return; }
    row = &t->rows[t->n++];
    row->epoch = epoch;
    row->frame = frame;
    row->clock = clock;
    memcpy(row->logits, logits, sizeof(row->logits));
    row->event = *event;
}

static void record_low(void *user, const float logits[4], uint64_t frame,
                       uint64_t clock, const en_v7_ctc_scored_event *event)
{
    record(user, 0u, logits, frame, clock, event);
}

static int feed(en_v7_capture_epoch *s, uint64_t ep, const int16_t *pcm,
                size_t n, uint64_t start, size_t max_chunk, trace *t)
{
    uint32_t rand = 3805u;
    for (size_t i = 0u; i < n;) {
        size_t chunk = max_chunk;
        if (!chunk) {
            rand = rand * UINT32_C(1664525) + UINT32_C(1013904223);
            chunk = 1u + ((rand >> 12u) % 521u);
        }
        if (chunk > n - i) chunk = n - i;
        CHECK(en_v7_capture_epoch_feed(s, ep, pcm + i, chunk, start + i, record, t) == EN_V7_KWS_OK);
        i += chunk;
    }
    return 0;
}

static int compare(const trace *a, const trace *b, uint64_t epoch, uint64_t offset)
{
    CHECK(!a->overflow && !b->overflow && a->n == b->n);
    for (size_t i = 0u; i < a->n; ++i) {
        const observation *p = &a->rows[i], *q = &b->rows[i];
        const en_v7_ctc_scored_event *e = &p->event, *f = &q->event;
        CHECK(p->epoch == epoch && p->frame == q->frame && p->clock == q->clock + offset);
        CHECK(memcmp(p->logits, q->logits, sizeof(p->logits)) == 0);
        CHECK(e->detected == f->detected && e->keyword_id == f->keyword_id);
        CHECK(e->available_after_sample == f->available_after_sample + offset);
        CHECK(e->score_available == f->score_available && e->window_frames == f->window_frames);
        CHECK(e->score == f->score && e->complete_margin == f->complete_margin);
        if (e->score_available)
            CHECK(e->window_first_frame_sample == f->window_first_frame_sample + offset);
    }
    return 0;
}

static size_t events(const trace *t, unsigned id)
{
    size_t count = 0u;
    for (size_t i = 0u; i < t->n; ++i) {
        if (t->rows[i].event.detected) {
            if (t->rows[i].event.keyword_id != id) return SIZE_MAX;
            ++count;
        }
    }
    return count;
}

static int rejected_low_level_reinit(unsigned id)
{
    en_v7_ctc_scored_parameters wrong = parameters;
    unsigned rejected = 0u;
    wrong.min_window_frames = 2u;
    for (unsigned i = 0u; i < 3u; ++i) {
        trace t = {0};
        int status;
        CHECK(en_v7_kws_scored_init(&low_level, &model, &parameters) == EN_V7_KWS_OK);
        CHECK(en_v7_kws_scored_feed(&low_level, phrase, 2048u, 0u, record_low, &t) == EN_V7_KWS_OK);
        CHECK(events(&t, id) == 0u && low_level.decoder.window_count > 1u);
        CHECK(en_v7_kws_scored_init(&low_level, i == 0u ? NULL : &model,
                                    i == 1u ? &wrong : i == 2u ? NULL : &parameters) == EN_V7_KWS_BAD_ARGUMENT);
        t.n = 0u;
        status = en_v7_kws_scored_feed(&low_level, terminal, 1024u, 2048u, record_low, &t);
        printf("candidate %u rejected init %u: feed status=%d frames=%zu events=%zu\n",
               id, i, status, t.n, events(&t, id));
        rejected += status == EN_V7_KWS_BAD_STATE && t.n == 0u &&
                    en_v7_kws_scored_reset(&low_level) == EN_V7_KWS_BAD_STATE &&
                    en_v7_kws_scored_discontinuity(&low_level, 4096u) == EN_V7_KWS_BAD_STATE;

        t.n = 0u;
        CHECK(en_v7_kws_scored_init(&low_level, &model, &parameters) == EN_V7_KWS_OK);
        CHECK(en_v7_kws_scored_feed(&low_level, phrase, 3072u, 0u, record_low, &t) == EN_V7_KWS_OK);
        CHECK(events(&t, id) == 1u);
    }
    CHECK(rejected == 3u);
    return 0;
}

typedef struct {
    unsigned attempts;
    unsigned violations;
} callback_guard;

static void reject_reentry(void *user, uint64_t epoch, const float logits[4],
                           uint64_t frame, uint64_t clock, const en_v7_ctc_scored_event *event)
{
    callback_guard *g = user;
    (void)logits;
    (void)frame;
    (void)event;
    ++g->attempts;
    /* Zero samples keeps this test safe even if the feed guard regresses. */
    if (en_v7_capture_epoch_feed(&capture, epoch, NULL, 0u, clock,
                                  reject_reentry, user) != EN_V7_KWS_BAD_STATE)
        ++g->violations;
    if (en_v7_capture_epoch_gap(&capture, epoch, clock + 1u) != EN_V7_KWS_BAD_STATE)
        ++g->violations;
    if (en_v7_capture_epoch_restart(&capture, epoch + 1u) != EN_V7_KWS_BAD_STATE)
        ++g->violations;
}

static int run(unsigned id)
{
    trace a = {0}, b = {0}, pre = {0}, detect = {0}, split = {0}, recover = {0};
    callback_guard blocked = {0};
    const size_t chunks[] = {1u, 159u, 160u, 511u, 512u, 0u};
    const uint64_t old = 5u, renewed = 6u, offset = 1023u;
    CHECK(fixture(id) == EN_V7_KWS_OK);
    CHECK(rejected_low_level_reinit(id) == 0);
    CHECK(en_v7_capture_epoch_init(&oracle, &model, &parameters, old) == EN_V7_KWS_OK);
    CHECK(feed(&oracle, old, suffix, SUFFIX, 0u, SUFFIX, &b) == 0);
    CHECK(b.n == 37u && b.rows[0].clock == 512u && b.rows[36].clock == 6272u);

    CHECK(en_v7_kws_scored_init(&low_level, &model, &parameters) == EN_V7_KWS_OK);
    CHECK(en_v7_kws_scored_feed(&low_level, prefix, PREFIX, 0u, record_low, &pre) == EN_V7_KWS_OK);
    CHECK(pre.n == 3u && pre.rows[2].clock == 832u);
    CHECK(en_v7_kws_scored_discontinuity(&low_level, offset) == EN_V7_KWS_OK);
    CHECK(en_v7_kws_scored_feed(&low_level, suffix, SUFFIX, offset, record_low, &a) == EN_V7_KWS_OK);
    CHECK(compare(&a, &b, 0u, offset) == 0);

    for (size_t i = 0u; i < sizeof(chunks) / sizeof(chunks[0]); ++i) {
        CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, old) == EN_V7_KWS_OK);
        a.n = 0u;
        CHECK(feed(&capture, old, suffix, SUFFIX, 0u, chunks[i], &a) == 0);
        CHECK(compare(&a, &b, old, 0u) == 0);

        CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, old) == EN_V7_KWS_OK);
        a.n = pre.n = 0u;
        CHECK(feed(&capture, old, prefix, PREFIX, 0u, chunks[i], &pre) == 0);
        CHECK(en_v7_capture_epoch_gap(&capture, old, PREFIX) == EN_V7_KWS_BAD_CLOCK);
        CHECK(en_v7_capture_epoch_gap(&capture, old, offset) == EN_V7_KWS_OK);
        CHECK(feed(&capture, old, suffix, SUFFIX, offset, chunks[i], &a) == 0);
        CHECK(compare(&a, &b, old, offset) == 0);

        CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, old) == EN_V7_KWS_OK);
        a.n = pre.n = 0u;
        CHECK(feed(&capture, old, prefix, PREFIX, 0u, chunks[i], &pre) == 0);
        CHECK(pre.n == 3u && pre.rows[0].clock == 512u && pre.rows[2].clock == 832u);
        CHECK(en_v7_capture_epoch_feed(&capture, renewed, suffix, 1u, 0u, record, &a) == EN_V7_KWS_BAD_CLOCK);
        CHECK(en_v7_capture_epoch_restart(&capture, old) == EN_V7_KWS_BAD_CLOCK);
        CHECK(en_v7_capture_epoch_restart(&capture, renewed) == EN_V7_KWS_OK);
        CHECK(en_v7_capture_epoch_feed(&capture, old, suffix, 1u, 0u, record, &a) == EN_V7_KWS_BAD_CLOCK);
        CHECK(en_v7_capture_epoch_gap(&capture, old, offset) == EN_V7_KWS_BAD_CLOCK);
        CHECK(en_v7_capture_epoch_feed(&capture, renewed, suffix, 1u, PREFIX, record, &a) == EN_V7_KWS_BAD_CLOCK);
        CHECK(a.n == 0u);
        CHECK(feed(&capture, renewed, suffix, SUFFIX, 0u, chunks[i], &a) == 0);
        CHECK(compare(&a, &b, renewed, 0u) == 0);
    }

    CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, old) == EN_V7_KWS_OK);
    CHECK(feed(&capture, old, phrase, sizeof(phrase) / sizeof(phrase[0]), 0u, 159u, &detect) == 0);
    CHECK(events(&detect, id) == 1u);
    CHECK(en_v7_capture_epoch_restart(&capture, renewed) == EN_V7_KWS_OK);
    CHECK(feed(&capture, renewed, phrase, sizeof(phrase) / sizeof(phrase[0]), 0u, 512u, &recover) == 0);
    CHECK(events(&recover, id) == 1u && capture.stream.decoder.event_count == 2u);

    CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, old) == EN_V7_KWS_OK);
    CHECK(feed(&capture, old, phrase, 2048u, 0u, 159u, &split) == 0);
    CHECK(events(&split, id) == 0u && capture.stream.decoder.window_count > 1u);
    CHECK(en_v7_capture_epoch_restart(&capture, renewed) == EN_V7_KWS_OK);
    CHECK(feed(&capture, renewed, terminal, 1024u, 0u, 511u, &split) == 0);
    CHECK(events(&split, id) == 0u && capture.stream.decoder.event_count == 0u);
    CHECK(en_v7_capture_epoch_restart(&capture, renewed + 1u) == EN_V7_KWS_OK);
    recover.n = 0u;
    CHECK(feed(&capture, renewed + 1u, phrase, sizeof(phrase) / sizeof(phrase[0]), 0u, 512u, &recover) == 0);
    CHECK(events(&recover, id) == 1u);

    split.n = 0u;
    CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, old) == EN_V7_KWS_OK);
    CHECK(feed(&capture, old, phrase, 2048u, 0u, 319u, &split) == 0);
    CHECK(events(&split, id) == 0u && capture.stream.decoder.window_count > 1u);
    CHECK(en_v7_capture_epoch_gap(&capture, old, 2208u) == EN_V7_KWS_OK);
    pre.n = 0u;
    CHECK(feed(&capture, old, terminal, 1024u, 2208u, 319u, &pre) == 0);
    CHECK(pre.n == 4u && pre.rows[0].clock == 2720u && events(&pre, id) == 0u);
    CHECK(capture.stream.decoder.event_count == 0u);

    CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, old) == EN_V7_KWS_OK);
    CHECK(en_v7_capture_epoch_restart(&capture, renewed) == EN_V7_KWS_OK);
    CHECK(en_v7_capture_epoch_gap(&capture, renewed, offset) == EN_V7_KWS_OK);
    a.n = 0u;
    CHECK(en_v7_capture_epoch_feed(&capture, renewed, suffix, 1u, 0u, record, &a) == EN_V7_KWS_BAD_CLOCK);
    CHECK(feed(&capture, renewed, suffix, SUFFIX, offset, 159u, &a) == 0);
    CHECK(compare(&a, &b, renewed, offset) == 0);

    CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, UINT64_MAX) == EN_V7_KWS_OK);
    CHECK(en_v7_capture_epoch_restart(&capture, 0u) == EN_V7_KWS_BAD_CLOCK);
    CHECK(en_v7_capture_epoch_feed(&capture, UINT64_MAX, suffix, 1u, 0u, NULL, &a) == EN_V7_KWS_BAD_ARGUMENT);
    CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, old) == EN_V7_KWS_OK);
    CHECK(en_v7_capture_epoch_feed(&capture, old, phrase, 512u, 0u,
                                   reject_reentry, &blocked) == EN_V7_KWS_OK);
    CHECK(blocked.attempts == 1u && blocked.violations == 0u);
    CHECK(en_v7_capture_epoch_feed(&capture, old, phrase + 512u, 160u, 512u,
                                   reject_reentry, &blocked) == EN_V7_KWS_OK);
    CHECK(blocked.attempts == 2u && blocked.violations == 0u);
    /* A validly encoded but tiny normalization scale accepts silent frames
     * and fails numerically on loud PCM later in the very same feed block. */
    writef(EN_V7_KWS_PARAMS + EN_V7_KWS_MEL_WEIGHTS + EN_V7_KWS_MELS, FLT_MIN);
    CHECK(en_v7_kws_model_load(&model, pack, sizeof(pack), id) == EN_V7_KWS_OK);
    CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, old) == EN_V7_KWS_OK);
    memset(bad_pcm, 0, sizeof(bad_pcm));
    for (size_t i = 1024u; i < 2048u; ++i) bad_pcm[i] = 30000;
    a.n = 0u;
    CHECK(en_v7_capture_epoch_feed(&capture, old, bad_pcm, 2048u, 0u, record, &a) == EN_V7_KWS_BAD_NUMERIC);
    CHECK(a.n > 0u && a.n < 10u && events(&a, id) == 0u);
    CHECK(en_v7_capture_epoch_restart(&capture, renewed) == EN_V7_KWS_BAD_STATE);
    CHECK(en_v7_capture_epoch_gap(&capture, old, 4096u) == EN_V7_KWS_BAD_STATE);
    CHECK(en_v7_capture_epoch_feed(&capture, old, bad_pcm, 2048u, 0u, record, &a) == EN_V7_KWS_BAD_STATE);
    CHECK(fixture(id) == EN_V7_KWS_OK);
    CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, renewed) == EN_V7_KWS_OK);
    a.n = 0u;
    CHECK(feed(&capture, renewed, suffix, SUFFIX, 0u, 160u, &a) == 0);
    CHECK(compare(&a, &b, renewed, 0u) == 0);
    printf("candidate %u: 20 exact suffix compares + core gap oracle; PCM detect/same-index-split/forward-split/recover = 1/0/0/1\n", id);
    return 0;
}

/* Finite weights can overflow inside a hidden block. ReLU must not
 * silently turn NaN or negative infinity into an apparently valid frame. */
static int hidden_overflow(unsigned id)
{
    const size_t bias = EN_V7_KWS_MELS * EN_V7_KWS_HIDDEN;
    const size_t block = bias + EN_V7_KWS_HIDDEN;
    const size_t memory_bias = block + EN_V7_KWS_HIDDEN *
        (EN_V7_KWS_HIDDEN + 1u + EN_V7_KWS_LEFT + 1u);
    const int16_t zeros[EN_V7_KWS_FFT] = {0};
    trace t = {0};
    for (unsigned mode = 0u; mode < 3u; ++mode) {
        const uint64_t epoch = 100u + mode;
        CHECK(fixture(id) == EN_V7_KWS_OK);
        memset(pack + 16u, 0, EN_V7_KWS_PARAMS * sizeof(float));
        if (mode == 2u) {
            /* Negative residual overflow with a finite zero projection. */
            writef(bias, -FLT_MAX);
            writef(memory_bias, -FLT_MAX);
        } else {
            /* Largest finite projection is legal; twice that overflows,
             * then the zero memory tap multiplies infinity by zero. */
            writef(bias, 2.0f);
            writef(block, mode == 0u ? FLT_MAX / 2.0f : FLT_MAX);
        }
        CHECK(en_v7_kws_model_load(&model, pack, sizeof(pack), id) == EN_V7_KWS_OK);
        CHECK(en_v7_capture_epoch_init(&capture, &model, &parameters, epoch) == EN_V7_KWS_OK);
        t.n = 0u;
        int status = en_v7_capture_epoch_feed(&capture, epoch, zeros, EN_V7_KWS_FFT,
                                               0u, record, &t);
        if (mode == 0u) {
            CHECK(status == EN_V7_KWS_OK && t.n == 1u);
            CHECK(t.rows[0].clock == EN_V7_KWS_FFT && t.rows[0].epoch == epoch);
            continue;
        }
        CHECK(status == EN_V7_KWS_BAD_NUMERIC && t.n == 0u);
        CHECK(en_v7_capture_epoch_restart(&capture, epoch + 1u) == EN_V7_KWS_BAD_STATE);
        CHECK(en_v7_capture_epoch_feed(&capture, epoch, zeros, EN_V7_KWS_FFT,
                                        0u, record, &t) == EN_V7_KWS_BAD_STATE);
        CHECK(t.n == 0u);
    }
    return 0;
}

int main(void)
{
    CHECK(run(1u) == 0);
    CHECK(run(2u) == 0);
    CHECK(hidden_overflow(1u) == 0);
    CHECK(hidden_overflow(2u) == 0);
    return 0;
}
