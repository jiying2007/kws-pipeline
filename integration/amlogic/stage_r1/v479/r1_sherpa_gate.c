#include "r1_sherpa_gate.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    kPacket = R1_SHERPA_GATE_PACKET_SAMPLES,
    kHistory = R1_SHERPA_GATE_HISTORY_PACKETS,
    kRewind = 16000,
    kHold = 22400,
    kBridge = 6400,
    kEncoderChunk = 2560,
    kQuietPackets = 10,
    kQuietPeak = 32,
    kOnsetPeak = 256,
};

struct r1_sherpa_gate {
    r1_sherpa_worker *worker;
    uint64_t segment, origin, captured, cursor, limit, expiry;
    uint64_t frame;
    unsigned prefix_ni, prefix_xiao;
    int active, restart;
    unsigned quiet_packets;
    uint64_t zero_until;
    unsigned char history[kHistory][2 * kPacket];
};

r1_sherpa_gate *r1_sherpa_gate_create(r1_sherpa_worker *worker)
{
    if (!worker)
        return NULL;
    r1_sherpa_gate *gate = calloc(1, sizeof *gate);
    if (gate)
        gate->worker = worker;
    return gate;
}

void r1_sherpa_gate_destroy(r1_sherpa_gate *gate)
{
    free(gate);
}

int r1_sherpa_gate_observe(r1_sherpa_gate *gate, uint64_t frame, const double *logits)
{
    if (!gate || !logits)
        return 0;
    if (!frame || frame - 1 != gate->frame)
        gate->prefix_ni = gate->prefix_xiao = 0;
    gate->frame = frame;

    unsigned highest = 1, next = 2;
    if (logits[next] > logits[highest]) {
        highest = 2;
        next = 1;
    }
    for (unsigned token = 3; token < FSMN_LOGIT_COUNT; ++token) {
        if (logits[token] > logits[highest]) {
            next = highest;
            highest = token;
        } else if (logits[token] > logits[next]) {
            next = token;
        }
    }
    const unsigned tokens[] = {1027, 1401, 1462, 2093};
    unsigned loose = 0, tight = 0;
    for (unsigned i = 0; i < sizeof tokens / sizeof tokens[0]; ++i) {
        const unsigned token = tokens[i];
        const double margin = logits[token] - logits[token == highest ? next : highest];
        const double voiced = logits[token] - logits[0];
        if (margin >= -2 && voiced >= -6)
            loose |= 1u << i;
        if (margin >= 0 && voiced >= -4)
            tight |= 1u << i;
    }
    /* In the saved masks, bit zero is the immediately preceding frame. */
    const unsigned prefix_ages_2_to_14 = 0x3ffeu;
    const int trigger = (tight & 5u) || ((loose & 2u) && (gate->prefix_ni & prefix_ages_2_to_14)) ||
        ((loose & 8u) && (gate->prefix_xiao & prefix_ages_2_to_14));
    gate->prefix_ni = (gate->prefix_ni << 1) | (loose & 1u);
    gate->prefix_xiao = (gate->prefix_xiao << 1) | ((loose >> 2) & 1u);
    return trigger;
}

static unsigned history_index(const r1_sherpa_gate *gate, uint64_t sample)
{
    return (unsigned)((sample - gate->origin) / kPacket % kHistory);
}

static void start(r1_sherpa_gate *gate, uint64_t end)
{
    const int resume = gate->active && gate->cursor == gate->limit && end - gate->limit <= kBridge;
    if (!resume) {
        const uint64_t seen = end - gate->origin;
        const uint64_t lookback = seen > kRewind ? seen - kRewind : 0;
        gate->cursor = gate->origin + lookback / kEncoderChunk * kEncoderChunk;
        gate->zero_until = 0;
        gate->restart = 1;
    }
    gate->active = 1;
}

static unsigned packet_peak(const unsigned char *pcm)
{
    unsigned peak = 0;
    for (size_t byte = 0; byte < 2 * kPacket; byte += 2) {
        const unsigned code = pcm[byte] | ((unsigned)pcm[byte + 1] << 8);
        const unsigned magnitude = code <= 32768U ? code : 65536U - code;
        if (magnitude > peak)
            peak = magnitude;
    }
    return peak;
}

static int quiet_onset(r1_sherpa_gate *gate, const r1_adla_capture_span *span, unsigned peak)
{
    if (peak <= kQuietPeak) {
        if (gate->quiet_packets < kQuietPackets)
            ++gate->quiet_packets;
        return 0;
    }
    const int rearm = peak >= kOnsetPeak && gate->quiet_packets == kQuietPackets &&
        gate->active && !gate->restart && gate->cursor == gate->limit && span->first_sample < gate->expiry;
    gate->quiet_packets = 0;
    if (!rearm)
        return 0;
    enum { WARM_PACKETS = 18 };
    gate->zero_until = span->first_sample - kQuietPackets * kPacket;
    /* Existing sample-clock budget permits synthetic silence only before the observed quiet run. */
    gate->cursor = span->first_sample - gate->origin >= WARM_PACKETS * kPacket ?
        span->first_sample - WARM_PACKETS * kPacket : gate->zero_until;
    gate->restart = 1;
    fprintf(stderr, "v471-quiet-rearm %llu %llu %llu\n", (unsigned long long)span->segment,
            (unsigned long long)gate->cursor, (unsigned long long)span->first_sample);
    return 1;
}

static enum r1_sherpa_gate_result admit(r1_sherpa_gate *gate)
{
    const r1_sherpa_worker_stats stats = r1_sherpa_worker_get_stats(gate->worker);
    if (stats.failed)
        return R1_SHERPA_GATE_UNAVAILABLE;
    const unsigned pending = stats.queued - stats.processed;
    if (pending > R1_SHERPA_WORKER_SLOTS)
        return R1_SHERPA_GATE_UNAVAILABLE;
    for (unsigned room = R1_SHERPA_WORKER_SLOTS - pending; room && gate->cursor < gate->limit; --room) {
        const r1_adla_capture_span span = {gate->segment, gate->origin, gate->cursor, gate->cursor + kPacket};
        static const unsigned char silence[2 * kPacket] = {0};
        const void *pcm = span.first_sample < gate->zero_until
            ? silence : gate->history[history_index(gate, span.first_sample)];
        const int result = gate->restart ? r1_sherpa_worker_try_restart(gate->worker, &span, pcm, 2 * kPacket)
                                         : r1_sherpa_worker_offer(gate->worker, &span, pcm, 2 * kPacket);
        if (result > 0 && gate->restart)
            return R1_SHERPA_GATE_OK;
        if (result)
            return R1_SHERPA_GATE_UNAVAILABLE;
        gate->restart = 0;
        gate->cursor = span.end_sample;
    }
    return R1_SHERPA_GATE_OK;
}

enum r1_sherpa_gate_result r1_sherpa_gate_feed(r1_sherpa_gate *gate,
    const r1_adla_capture_span *span, const void *pcm, size_t bytes, int trigger)
{
    if (!gate || !span || !pcm || bytes != 2 * kPacket || !span->segment ||
        span->segment < gate->segment || span->segment_origin > span->first_sample ||
        span->end_sample < span->first_sample || span->end_sample - span->first_sample != kPacket)
        return R1_SHERPA_GATE_INVALID;
    if (span->segment != gate->segment) {
        if (span->first_sample != span->segment_origin || (gate->segment && span->first_sample < gate->captured))
            return R1_SHERPA_GATE_INVALID;
        gate->segment = span->segment;
        gate->origin = span->segment_origin;
        gate->cursor = gate->limit = span->first_sample;
        gate->active = 0;
        gate->quiet_packets = 0;
        gate->zero_until = 0;
    } else if (span->segment_origin != gate->origin || span->first_sample != gate->captured) {
        return R1_SHERPA_GATE_INVALID;
    }
    gate->captured = span->end_sample;
    memcpy(gate->history[history_index(gate, span->first_sample)], pcm, bytes);
    int lost = 0;
    if (gate->cursor < gate->limit && span->end_sample - gate->cursor > kHistory * kPacket) {
        /* This packet overwrote the oldest unsent PCM. Keep the new capture
         * history and never send stale ring contents under the old timestamp. */
        gate->cursor = gate->limit = span->end_sample;
        gate->active = 0;
        lost = 1;
    }
    const int reopened = quiet_onset(gate, span, packet_peak(pcm));
    if (trigger || reopened) {
        if (!gate->active || span->end_sample > gate->expiry) {
            lost |= gate->cursor < gate->limit;
            start(gate, span->end_sample);
        }
        gate->expiry = span->end_sample > UINT64_MAX - kHold ? UINT64_MAX : span->end_sample + kHold;
    }
    if (gate->active && span->end_sample <= gate->expiry)
        gate->limit = span->end_sample;
    const enum r1_sherpa_gate_result result = admit(gate);
    if (result == R1_SHERPA_GATE_OK && lost)
        return R1_SHERPA_GATE_HISTORY_LOST;
    return result;
}

int r1_sherpa_gate_flush(r1_sherpa_gate *gate)
{
    if (!gate)
        return R1_SHERPA_GATE_INVALID;
    const enum r1_sherpa_gate_result result = admit(gate);
    return result == R1_SHERPA_GATE_OK ? (gate->cursor < gate->limit) : result;
}
