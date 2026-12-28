#include "kws_pipeline/kws.h"
#include "tool_io.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

#define BLOCK_SAMPLES 320u

int main(int argc, char **argv) {
  uint8_t *model_blob = NULL;
  uint8_t *pack_blob = NULL;
  size_t model_bytes = 0u;
  size_t pack_bytes = 0u;
  kws_model_t model;
  kws_keyword_pack_t pack;
  kws_engine_t *engine = NULL;
  void *arena = NULL;
  int16_t pcm[BLOCK_SAMPLES];
  int exit_code = 1;

  if (argc != 4) {
    fprintf(stderr, "usage: %s model.kwm keywords.kwk recording-id < pcm16le.raw\n", argv[0]);
    return 2;
  }
#if defined(_WIN32)
  /* Text mode would translate CRLF and treat 0x1A as end of file, either of
   * which corrupts a raw PCM16 stream arriving from a pipe or a redirect. */
  if (_setmode(_fileno(stdin), _O_BINARY) == -1) {
    fprintf(stderr, "cannot switch stdin to binary mode\n");
    return 2;
  }
#endif
  if (kws_tool_read_file(argv[1], &model_blob, &model_bytes) == 0 ||
      kws_tool_read_file(argv[2], &pack_blob, &pack_bytes) == 0) {
    fprintf(stderr, "cannot read model or keyword pack\n");
    goto cleanup;
  }
  if (kws_model_open(model_blob, model_bytes, &model) != KWS_OK ||
      kws_keyword_pack_open(pack_blob, pack_bytes, &model, &pack) != KWS_OK) {
    fprintf(stderr, "invalid model or keyword pack\n");
    goto cleanup;
  }
  arena = malloc(kws_engine_required_bytes(&model));
  if (arena == NULL ||
      kws_engine_init(arena, kws_engine_required_bytes(&model), &model, NULL,
                      &engine) != KWS_OK ||
      kws_engine_set_keyword_pack(engine, &pack) != KWS_OK) {
    fprintf(stderr, "cannot initialize KWS engine\n");
    goto cleanup;
  }

  for (;;) {
    /* Element-sized fread would hide a trailing half-sample at EOF. */
    size_t got_bytes = fread(pcm, 1u, sizeof(pcm), stdin);
    size_t got;
    if (got_bytes % sizeof(pcm[0]) != 0u) {
      fprintf(stderr, "raw PCM input ends with partial PCM16 sample\n");
      goto cleanup;
    }
    got = got_bytes / sizeof(pcm[0]);
    if (got == 0u) {
      if (ferror(stdin) != 0) {
        fprintf(stderr, "raw PCM input error\n");
        goto cleanup;
      }
      break;
    }
    {
      kws_detection_t hit;
      int detected = 0;
      if (kws_engine_accept_pcm16(engine, pcm, got, &hit, &detected) != KWS_OK) {
        fprintf(stderr, "KWS runtime error\n");
        goto cleanup;
      }
      if (detected != 0) {
        fputs("{\"recording\":", stdout);
        kws_tool_print_json_string(stdout, argv[3]);
        fprintf(stdout,
                ",\"keyword_id\":%u,\"time_s\":%.6f,\"confidence\":%.6f}\n",
                hit.keyword_id,
                (double)hit.end_sample / (double)KWS_SAMPLE_RATE_HZ,
                (double)hit.confidence);
        if (fflush(stdout) != 0) {
          goto cleanup;
        }
      }
    }
    if (got != BLOCK_SAMPLES) {
      if (ferror(stdin) != 0) {
        fprintf(stderr, "raw PCM input error\n");
        goto cleanup;
      }
      break;
    }
  }
  /* Supply/consumption proof: report the samples the engine actually accepted.
   * The FAR harness compares this against the samples it wrote to stdin, so a
   * runner that silently truncates (e.g. text-mode 0x1A on Windows) is caught
   * instead of producing a longer-looking evidence stream. Emitted on success
   * only; failed runs already exit non-zero. */
  fprintf(stdout, "{\"type\":\"stats\",\"recording\":");
  kws_tool_print_json_string(stdout, argv[3]);
  fprintf(stdout, ",\"processed_samples\":%llu}\n",
          (unsigned long long)kws_engine_processed_samples(engine));
  if (fflush(stdout) != 0) {
    goto cleanup;
  }
  exit_code = 0;

cleanup:
  free(arena);
  free(pack_blob);
  free(model_blob);
  return exit_code;
}
