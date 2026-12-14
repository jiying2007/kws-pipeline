/* Host-only offline ASR. One recognizer, independent streams, no audio files. */
#include <sherpa-onnx/c-api/c-api.h>
#include <stdint.h>
#include <stdio.h>

static float samples[16000 * 30];

static int process(const SherpaOnnxOfflineRecognizer *recognizer) {
    for (;;) {
        uint32_t n;
        if (fread(&n, 1, sizeof(n), stdin) != sizeof(n)) return 2;
        if (!n) return getchar() == EOF && !ferror(stdin) ? 0 : 2;
        if (n < 1600 || n > sizeof(samples) / sizeof(samples[0])) return 2;
        for (uint32_t i = 0; i < n; ++i) {
            int16_t value;
            if (fread(&value, sizeof(value), 1, stdin) != 1) return 2;
            samples[i] = value / 32768.0f;
        }
        const SherpaOnnxOfflineStream *stream = SherpaOnnxCreateOfflineStream(recognizer);
        if (!stream) return 3;
        SherpaOnnxAcceptWaveformOffline(stream, 16000, samples, (int32_t)n);
        SherpaOnnxDecodeOfflineStream(recognizer, stream);
        const char *json = SherpaOnnxGetOfflineStreamResultAsJson(stream);
        int failed = !json || puts(json) == EOF;
        if (json) SherpaOnnxDestroyOfflineStreamResultJson(json);
        SherpaOnnxDestroyOfflineStream(stream);
        if (failed) return 4;
    }
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    SherpaOnnxOfflineRecognizerConfig config = {0};
    config.feat_config.sample_rate = 16000;
    config.feat_config.feature_dim = 80;
    config.model_config.zipformer_ctc.model = argv[1];
    config.model_config.tokens = argv[2];
    config.model_config.num_threads = 1;
    config.model_config.provider = "cpu";
    config.decoding_method = "greedy_search";
    const SherpaOnnxOfflineRecognizer *r = SherpaOnnxCreateOfflineRecognizer(&config);
    if (!r) return 3;
    int status = process(r);
    SherpaOnnxDestroyOfflineRecognizer(r);
    return status;
}
