#include "v7_capture_binding.h"
#include "../../tools/sha256.h"

#ifdef EN_V7_LINUX_RESOURCE_CAPTURE
#include "v7_scored_resource_capture.h"
#endif

#include <stdio.h>
#include <string.h>

#define REQUIRE(p) do { if (!(p)) { fprintf(stderr, "line %d: %s\n", __LINE__, #p); return 1; } } while (0)

static uint8_t pack[EN_V7_KWS_PACK_BYTES], record[EN_V7_SCORED_BINDING_BYTES];
static en_v7_kws_model model;
static en_v7_capture_epoch capture;
static const int16_t pcm[863];
static const char afe[] = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
static const char firmware[] = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

typedef struct { unsigned count, wrong; uint64_t epoch, first; } receipt;

static void little(uint8_t *out, uint64_t value, size_t count)
{
    while (count--) { *out++ = (uint8_t)value; value >>= 8u; }
}

static void putdouble(uint8_t *out, double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    little(out, bits, sizeof(bits));
}

static void on_frame(void *user, uint64_t epoch, const float *z, uint64_t index, uint64_t available,
                     const en_v7_ctc_scored_event *event)
{
    receipt *r = user;
    if (epoch != r->epoch || index != r->count ||
        available != r->first + 160u * r->count || event->available_after_sample != available ||
        event->detected || z[0] != 0.0f || z[1] != 0.0f || event->keyword_id != 0u)
        ++r->wrong;
    ++r->count;
}

#ifdef EN_V7_LINUX_RESOURCE_CAPTURE
static en_v7_scored_resource_capture resource;
static unsigned reentrant_fail;

static void try_retire(void *user, uint64_t epoch, const float *z, uint64_t index,
                       uint64_t available, const en_v7_ctc_scored_event *event)
{
    if (en_v7_scored_resource_retire(&resource) != EN_V7_KWS_BAD_STATE) ++reentrant_fail;
    on_frame(user, epoch, z, index, available, event);
}

static int test_resource(const en_v7_device_identity *good, const char *hash, uint64_t epoch)
{
    en_v7_scored_resource_row row = {0};
    en_v7_device_identity invalid = *good;
    receipt r = {0, 0, epoch, 512};
    uint64_t ready;
    char line[768];
    FILE *journal = tmpfile();
    REQUIRE(journal != NULL);
    REQUIRE(en_v7_scored_resource_now(NULL) == EN_V7_KWS_BAD_ARGUMENT);
    REQUIRE(en_v7_scored_resource_feed(&resource, epoch, pcm, 512, 0, 0,
                                       try_retire, &r, &row) == EN_V7_KWS_BAD_STATE);
    invalid.binding_sha256 = afe;
    REQUIRE(en_v7_scored_resource_start(&resource, &model, pack, sizeof(pack), record,
        sizeof(record), &invalid, epoch) == EN_V7_KWS_BAD_MODEL);
    REQUIRE(en_v7_scored_resource_start(&resource, &model, pack, sizeof(pack), record,
        sizeof(record), good, epoch) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_start(&resource, &model, pack, sizeof(pack), record,
        sizeof(record), good, epoch + 1u) == EN_V7_KWS_BAD_STATE);
    REQUIRE(en_v7_scored_resource_now(&ready) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_feed(&resource, epoch, pcm, 512, 0, ready,
                                       try_retire, &r, &row) == EN_V7_KWS_OK);
    REQUIRE(r.count == 1 && r.wrong == 0 && reentrant_fail == 0);
    REQUIRE(row.ready_ns == ready && ready <= row.processing_start_ns &&
            row.processing_start_ns <= row.processing_complete_ns);
    REQUIRE(row.sequence == 0 && row.samples == 512 && strcmp(row.loaded_binding_sha256, hash) == 0);
    REQUIRE(en_v7_scored_resource_write(journal, &row, "fixture", "bad\"") == EN_V7_KWS_BAD_ARGUMENT);
    REQUIRE(ftell(journal) == 0L);
    REQUIRE(en_v7_scored_resource_write(journal, &row, "fixture", "test-clock") == EN_V7_KWS_OK);
    rewind(journal);
    REQUIRE(fgets(line, sizeof(line), journal) && strstr(line, hash) && strstr(line, "\"processing_ns\":"));
    REQUIRE(fclose(journal) == 0);
    do {
        uint64_t now;
        REQUIRE(en_v7_scored_resource_now(&now) == EN_V7_KWS_OK);
        if (now > ready) { ready = now; break; }
    } while (1);
    REQUIRE(en_v7_scored_resource_feed(&resource, epoch, pcm, 160, 512, ready,
                                       try_retire, &r, &row) == EN_V7_KWS_OK);
    REQUIRE(row.sequence == 1 && row.samples == 160 && r.count == 2 && r.wrong == 0);
    do {
        uint64_t now;
        REQUIRE(en_v7_scored_resource_now(&now) == EN_V7_KWS_OK);
        if (now > ready) { ready = now; break; }
    } while (1);
    REQUIRE(en_v7_scored_resource_feed(&resource, epoch, pcm, 160, 673, ready,
                                       try_retire, &r, &row) == EN_V7_KWS_BAD_CLOCK);
    REQUIRE(row.sequence == 1 && r.count == 2);
    REQUIRE(en_v7_scored_resource_feed(&resource, epoch, pcm, 160, 672, ready,
                                       try_retire, &r, &row) == EN_V7_KWS_BAD_STATE);
    REQUIRE(en_v7_scored_resource_start(&resource, &model, pack, sizeof(pack), record,
        sizeof(record), good, epoch) == EN_V7_KWS_BAD_CLOCK);
    REQUIRE(en_v7_scored_resource_start(&resource, &model, pack, sizeof(pack), record,
        sizeof(record), good, epoch + 1u) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_feed(&resource, epoch + 1u, pcm, 512, 0, UINT64_MAX,
                                       try_retire, &r, &row) == EN_V7_KWS_BAD_CLOCK);
    REQUIRE(row.sequence == 1 && r.count == 2);
    REQUIRE(en_v7_scored_resource_start(&resource, &model, pack, sizeof(pack), record,
        sizeof(record), good, epoch + 2u) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_retire(&resource) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_feed(&resource, epoch + 2u, pcm, 512, 0, ready,
                                       try_retire, &r, &row) == EN_V7_KWS_BAD_STATE);
    return 0;
}
static int test_producer_loss(const en_v7_device_identity *good, uint64_t epoch)
{
    en_v7_scored_resource_producer producer = {0};
    en_v7_scored_resource_ticket ticket = {0};
    en_v7_scored_resource_row row = {0};
    receipt r = {0, 0, epoch, 512};
    FILE *seal = tmpfile();
    char line[512];
    REQUIRE(seal != NULL);
    REQUIRE(en_v7_scored_resource_producer_begin(&producer, epoch) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_start(&resource, &model, pack, sizeof(pack), record,
        sizeof(record), good, epoch) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_producer_stamp(&producer, 512u, &ticket) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_feed(&resource, ticket.capture_epoch, pcm, ticket.samples,
        ticket.first_sample, ticket.ready_ns, try_retire, &r, &row) == EN_V7_KWS_OK);
    REQUIRE(row.capture_epoch == epoch && row.first_sample == 0 && r.count == 1);
    /* Simulated frame-pool refusal: 160 frames were produced before allocation
     * but not committed. The next committed sequence would still be 1. */
    REQUIRE(en_v7_scored_resource_producer_stamp(&producer, 160u, &ticket) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_producer_loss(&producer) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_producer_stamp(&producer, 160u, &ticket) == EN_V7_KWS_OK);
    REQUIRE(ticket.first_sample == 672u && resource.sequence == 1u);
    REQUIRE(en_v7_scored_resource_feed(&resource, ticket.capture_epoch, pcm, ticket.samples,
        ticket.first_sample, ticket.ready_ns, try_retire, &r, &row) == EN_V7_KWS_BAD_CLOCK);
    REQUIRE(row.sequence == 0 && row.first_sample == 0 && r.count == 1);
    REQUIRE(en_v7_scored_resource_producer_seal(seal, &producer, "fx", "linux") == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_producer_seal(seal, &producer, "fx", "linux") == EN_V7_KWS_BAD_STATE);
    REQUIRE(en_v7_scored_resource_producer_begin(&producer, epoch) == EN_V7_KWS_BAD_STATE);
    REQUIRE(en_v7_scored_resource_producer_stamp(&producer, 160u, &ticket) == EN_V7_KWS_BAD_STATE);
    rewind(seal);
    REQUIRE(fgets(line, sizeof(line), seal) && strstr(line, "\"produced_blocks\":3") &&
            strstr(line, "\"produced_frames\":832") && strstr(line, "\"loss_seen\":true"));
    REQUIRE(fclose(seal) == 0);
    return 0;
}
#endif

static int run(unsigned id)
{
    char binding[65], pack_digest[65];
    en_v7_device_identity good = {0}, invalid;
    receipt r = {0u, 0u, 7u, 512u};
    memcpy(pack, "KWSV7C01", 8u);
    little(pack + 8u, 1u, 4u);
    little(pack + 12u, EN_V7_KWS_FLOATS, 4u);
    for (size_t i = 0; i < EN_V7_KWS_MELS; ++i) {
        little(pack + 16u + 4u * (EN_V7_KWS_PARAMS + i), UINT32_C(0x3f800000), 4u);
        little(pack + 16u + 4u * (EN_V7_KWS_PARAMS + EN_V7_KWS_MEL_WEIGHTS + EN_V7_KWS_MELS + i),
               UINT32_C(0x3f800000), 4u);
    }
    kws_sha256_memory_hex(pack, sizeof(pack), pack_digest);
    memcpy(record, "KWV7S001", 8u);
    little(record + 8u, id, 4u);
    little(record + 12u, 3u, 4u);
    little(record + 16u, 32u, 4u);
    little(record + 20u, 1600u, 8u);
    putdouble(record + 28u, 9.25);
    putdouble(record + 36u, 1.5);
    memcpy(record + 44u, pack_digest, 64u);
    memcpy(record + 108u, afe, 64u);
    memcpy(record + 172u, firmware, 64u);
    kws_sha256_memory_hex(record, sizeof(record), binding);
    good.keyword_id = id;
    good.binding_sha256 = binding;
    good.frontend_sha256 = afe;
    good.firmware_sha256 = firmware;

    REQUIRE(en_v7_scored_capture_device_start(&capture, &model, pack, sizeof(pack), record,
                                               sizeof(record), &good, r.epoch) == EN_V7_KWS_OK);
    REQUIRE(capture.stream.decoder.keyword_id == id && capture.stream.decoder.parameters.cooldown_samples == 1600u &&
            capture.stream.decoder.parameters.score_threshold == 9.25 &&
            capture.stream.decoder.parameters.min_complete_margin == 1.5);
    REQUIRE(en_v7_capture_epoch_feed(&capture, r.epoch, pcm, 319u, 0u, on_frame, &r) == EN_V7_KWS_OK);
    REQUIRE(en_v7_capture_epoch_feed(&capture, r.epoch, pcm + 319u, 544u, 319u, on_frame, &r) == EN_V7_KWS_OK);
    REQUIRE(r.count == 3u && r.wrong == 0u);
    REQUIRE(en_v7_capture_epoch_gap(&capture, r.epoch, 1023u) == EN_V7_KWS_OK);
    r.count = 0u;
    r.first = 1535u;
    REQUIRE(en_v7_capture_epoch_feed(&capture, r.epoch, pcm, 512u, 1023u, on_frame, &r) == EN_V7_KWS_OK);
    REQUIRE(r.count == 1u && r.wrong == 0u);
    REQUIRE(en_v7_capture_epoch_restart(&capture, 8u) == EN_V7_KWS_OK);
    REQUIRE(en_v7_capture_epoch_feed(&capture, 7u, pcm, 512u, 0u, on_frame, &r) == EN_V7_KWS_BAD_CLOCK);
    r.count = 0u;
    r.epoch = 8u;
    r.first = 512u;
    REQUIRE(en_v7_capture_epoch_feed(&capture, r.epoch, pcm, 512u, 0u, on_frame, &r) == EN_V7_KWS_OK);
    REQUIRE(r.count == 1u && r.wrong == 0u);

    for (unsigned i = 0; i < 6u; ++i) {
        uint64_t epoch = 9u + i;
        size_t record_size = sizeof(record);
        REQUIRE(en_v7_scored_capture_device_start(&capture, &model, pack, sizeof(pack), record,
                                                   sizeof(record), &good, epoch) == EN_V7_KWS_OK);
        invalid = good;
        switch (i) {
            case 0: invalid.binding_sha256 = afe; break;
            case 1: invalid.frontend_sha256 = firmware; break;
            case 2: invalid.firmware_sha256 = afe; break;
            case 3: invalid.keyword_id = 3u - id; break;
            case 4: pack[sizeof(pack) - 1u] ^= 1u; break;
            case 5: --record_size; break;
        }
        REQUIRE(en_v7_scored_capture_device_start(&capture, &model, pack, sizeof(pack), record,
                                                   record_size, &invalid, epoch) == EN_V7_KWS_BAD_MODEL);
        REQUIRE(en_v7_capture_epoch_feed(&capture, epoch, pcm, 512u, 0u, on_frame, &r) == EN_V7_KWS_BAD_STATE);
        REQUIRE(en_v7_capture_epoch_restart(&capture, epoch + 1u) == EN_V7_KWS_BAD_STATE);
        REQUIRE(model.magic == 0u && r.count == 1u && r.wrong == 0u);
        if (i == 4u) pack[sizeof(pack) - 1u] ^= 1u;
    }
    /* Reusing model storage is supported, but the old capture must not
     * consume replacement PCM or callbacks under its original binding. */
    for (unsigned replacement = 0u; replacement < 4u; ++replacement) {
        const uint64_t epoch = 30u + 3u * replacement;
        REQUIRE(en_v7_scored_capture_device_start(&capture, &model, pack, sizeof(pack), record,
                                                   sizeof(record), &good, epoch) == EN_V7_KWS_OK);
        r = (receipt){0u, 0u, epoch, 512u};
        REQUIRE(en_v7_capture_epoch_feed(&capture, epoch, pcm, 512u, 0u,
                                         on_frame, &r) == EN_V7_KWS_OK);
        REQUIRE(r.count == 1u && r.wrong == 0u);
        if (replacement == 1u) little(pack + 16u, UINT32_C(0x3f800000), 4u);
        REQUIRE(en_v7_kws_model_load(&model, pack, sizeof(pack), replacement == 0u ? 3u - id :
                                     replacement == 3u ? 0u : id) ==
                (replacement == 3u ? EN_V7_KWS_BAD_MODEL : EN_V7_KWS_OK));
        if (replacement == 1u) little(pack + 16u, 0u, 4u);
        switch (replacement) {
            case 1:
                REQUIRE(en_v7_capture_epoch_gap(&capture, epoch, 1024u) == EN_V7_KWS_BAD_STATE);
                break;
            case 2:
                REQUIRE(en_v7_capture_epoch_restart(&capture, epoch + 1u) == EN_V7_KWS_BAD_STATE);
                break;
            default:
                REQUIRE(en_v7_capture_epoch_feed(&capture, epoch, pcm, 160u, 512u,
                                                 on_frame, &r) == EN_V7_KWS_BAD_STATE);
                break;
        }
        REQUIRE(capture.stream.acoustic.next_sample == 512u && r.count == 1u && r.wrong == 0u);
        REQUIRE(en_v7_capture_epoch_feed(&capture, epoch, pcm, 160u, 512u, on_frame,
                                         &r) == EN_V7_KWS_BAD_STATE);
        REQUIRE(en_v7_scored_capture_device_start(&capture, &model, pack, sizeof(pack), record,
                                                   sizeof(record), &good, epoch + 2u) == EN_V7_KWS_OK);
        r = (receipt){0u, 0u, epoch + 2u, 512u};
        REQUIRE(en_v7_capture_epoch_feed(&capture, r.epoch, pcm, 512u, 0u,
                                         on_frame, &r) == EN_V7_KWS_OK);
        REQUIRE(r.count == 1u && r.wrong == 0u);
    }

#ifdef EN_V7_LINUX_RESOURCE_CAPTURE
    REQUIRE(test_resource(&good, binding, 100u * id) == 0);
    REQUIRE(test_producer_loss(&good, 100u * id + 10u) == 0);
#endif
    printf("ID %u: frozen parameters + PCM gap/reopen verified; 6/6 binding negatives and 4/4 model reload paths fail closed\n", id);
    return 0;
}

#ifdef EN_V7_LINUX_RESOURCE_CAPTURE
static int test_producer_seal_io(void)
{
    en_v7_scored_resource_producer producer = {0};
    en_v7_scored_resource_ticket ticket;
    char buffer[1024];
    FILE *output = fopen("/dev/full", "w");
    REQUIRE(output != NULL);
    REQUIRE(setvbuf(output, buffer, _IOFBF, sizeof(buffer)) == 0);
    REQUIRE(en_v7_scored_resource_producer_begin(&producer, 7u) == EN_V7_KWS_OK);
    REQUIRE(en_v7_scored_resource_producer_stamp(&producer, 160u, &ticket) == EN_V7_KWS_OK);
    const int result = en_v7_scored_resource_producer_seal(output, &producer, "fx", "linux");
    const int io_error = ferror(output);
    const int close_result = fclose(output);
    if (result != EN_V7_KWS_BAD_STATE)
        fprintf(stderr, "seal returned %d, ferror=%d, fclose=%d\n", result, io_error, close_result);
    REQUIRE(result == EN_V7_KWS_BAD_STATE && io_error != 0);
    output = tmpfile();
    REQUIRE(output != NULL);
    REQUIRE(en_v7_scored_resource_producer_seal(output, &producer, "fx", "linux") == EN_V7_KWS_BAD_STATE);
    REQUIRE(en_v7_scored_resource_producer_stamp(&producer, 160u, &ticket) == EN_V7_KWS_BAD_STATE);
    REQUIRE(fclose(output) == 0);
    return 0;
}
#endif

int main(void)
{
#ifdef EN_V7_LINUX_RESOURCE_CAPTURE
    REQUIRE(test_producer_seal_io() == 0);
#endif
    REQUIRE(run(1u) == 0);
    REQUIRE(run(2u) == 0);
    return 0;
}
