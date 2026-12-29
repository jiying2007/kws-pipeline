#ifndef KWS_CONTINUOUS_PCEN_H
#define KWS_CONTINUOUS_PCEN_H
#include <stddef.h>
typedef struct { double smooth[80]; int initialized; } kws_english_pcen;
void kws_english_pcen_reset(kws_english_pcen *s);
/* Energy row-major 80 bands, PCM16-scale power. No allocation, preserve state across calls. */
int kws_english_pcen_push(kws_english_pcen *s,const double *energies,size_t frames,float *out);
#endif
