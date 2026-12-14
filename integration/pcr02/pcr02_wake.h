#ifndef PCR02_WAKE_H
#define PCR02_WAKE_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct pcr02_wake pcr02_wake;
typedef struct {
    uint32_t keyword_id; /* KWS 1 = 你好小窝, 2 = 小窝小窝 */
    unsigned slot;       /* PCR02 0 = 小窝小窝, 1 = 你好小窝 */
    const char *word;
    float confidence; /* -1 for an unscored R1 research proposal */
    uint64_t end_sample; /* segment-relative input dependency for R1, not word end */
} pcr02_hit;
typedef void (*pcr02_sink)(void *, const pcr02_hit *);

/* Single owner. A synchronous sink may copy the hit but must not reenter.
 * Input: 16 kHz mono PCM16LE, whole samples. Reset at every capture gap.
 * The pack sets base thresholds. Optional per-word floors can only raise them.
 * R1 has no calibrated score and accepts only zero floors. */
pcr02_wake *pcr02_open(pcr02_sink sink, void *user);
void pcr02_close(pcr02_wake *wake);
void pcr02_reset(pcr02_wake *wake);
int pcr02_feed(pcr02_wake *wake, const void *pcm, size_t bytes);
int pcr02_set_floors(pcr02_wake *wake, float nihao, float repeat);
/* Protected R1 builds return event_model_sha256 from research-model.json.
 * The embedded package alone does not identify the selected suffix row. */
const char *pcr02_model_sha256(void);
const char *pcr02_pack_sha256(void); /* R1 returns the frontend table digest */
#ifdef __cplusplus
}
#endif
#endif
