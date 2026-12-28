#ifndef KWS_RANK_ENERGY_H
#define KWS_RANK_ENERGY_H
#include <stdint.h>
#include <stddef.h>
#define KWS_ENERGY_HOP 80u
#define KWS_ENERGY_RING 320u
#define KWS_RANK_FEATURES 9u
typedef struct {
 uint64_t prefix[KWS_ENERGY_RING],total,samples;
} kws_rank_energy_state;
void kws_rank_energy_init(kws_rank_energy_state *s);
int kws_rank_energy_feed(kws_rank_energy_state *s,const int16_t *pcm,size_t n);
/* Input row has 2 roles per age; output is negative rank score (lower better).
   Input count must be exact causal availability: 880 + 640*tick. */
int kws_rank_energy_scores(const kws_rank_energy_state *s,const double *distance,size_t ages,const double duration[2],const double weight[9],const double mean[9],const double sd[9],double *out);
#endif
