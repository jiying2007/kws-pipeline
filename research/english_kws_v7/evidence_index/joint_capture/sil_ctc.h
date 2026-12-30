#ifndef KWS_SIL_CTC_H
#define KWS_SIL_CTC_H
#include <stddef.h>
#include <stdint.h>
/* Blank=0, phoneme 1..39, explicit SIL=40. Query contains phones only.
   Union q, SIL q, q SIL, SIL q SIL; identical physical span denominator. */
int kws_sil_ctc_span(const float*,size_t,const double*,const uint16_t*,size_t,double*,double*,double*);
int kws_sil_ctc_scan(const float*,size_t,const double*,const uint16_t*,size_t,const uint16_t*,size_t,const uint16_t*,size_t,float*,uint16_t*);
#endif
