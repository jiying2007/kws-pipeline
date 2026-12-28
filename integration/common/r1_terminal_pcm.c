#include "r1_terminal_pcm.h"

#include <math.h>
#include <string.h>

enum { WINDOW = R1_TERMINAL_WINDOW, HOP = R1_TERMINAL_HOP,
       FFT = R1_TERMINAL_FFT, PACKED = FFT / 2, MEL = R1_TERMINAL_MEL };
static const double pi = 3.14159265358979323846;

/* V59 ridge head fitted on 36 original AISHELL-3 recordings.
 * Frozen verification receipt records the full training and weight identity. */
static const float bias = 0.1426590833f;
static const float coefficients[3][MEL] = {
    { 0.03454797142f, -0.06829759279f, 0.0398168187f, -0.002203474858f, -0.09118397316f,
      0.01712001604f, -0.01859908567f, 0.03304694721f, 0.003689203485f, -0.02953701686f,
      -0.026600984f, 0.03661599507f, 0.05409813374f, 0.08182631851f, -0.01332036032f,
      0.002362618531f, -0.02013548039f, 0.04449909227f, -0.04434914927f, 0.01061369644f,
      0.04000410375f },
    { 0.04744896419f, -0.0100573512f, 0.03024982018f, 0.01865185216f, -0.05629339706f,
      0.02394257052f, 0.04660667798f, 0.03441043694f, -0.001995908685f, -0.008652706302f,
      -0.01958209933f, 0.01354553809f, 0.01925105168f, 0.04748843763f, -0.04930012086f,
      0.01575303677f, -0.03604308865f, 0.01758516138f, -0.07744598688f, -0.04121081563f,
      -0.01363995228f },
    { 0.01908138468f, -0.07402912687f, -0.02029106751f, -0.06960533626f, -0.02810374224f,
      -0.01594142604f, -0.000648689659f, 0.04738847735f, 0.0432515679f, 0.04747683268f,
      0.05228960349f, 0.04781570848f, -0.08550938811f, 0.02980269558f, -0.0764248553f,
      -0.04925776388f, -0.1107854315f, 0.03982807911f, 0.04821798716f, 0.03313695366f,
      -0.03275403004f }
};

static double hz_to_mel(double hz)
{
    return 2595.0 * log10(1.0 + hz / 700.0);
}

void r1_terminal_pcm_init(r1_terminal_pcm *s)
{
    for (int i = 0; i < WINDOW; ++i)
        s->hann[i] = (float)(0.5 - 0.5 * cos(2.0 * pi * i / (WINDOW - 1)));
    for (int i = 0; i < FFT / 2; ++i) {
        s->twiddle_real[i] = (float)cos(2.0 * pi * i / FFT);
        s->twiddle_imag[i] = (float)-sin(2.0 * pi * i / FFT);
    }
    s->reversed[0] = 0;
    for (int i = 1; i < PACKED; ++i)
        s->reversed[i] = (s->reversed[i / 2] >> 1) | ((i & 1) * (PACKED / 2));

    double lowest = hz_to_mel(150.0);
    double step = (hz_to_mel(3800.0) - lowest) / (MEL - 1);
    for (int i = 0; i <= FFT / 2; ++i) {
        double position = (hz_to_mel(16000.0 * i / FFT) - lowest) / step;
        int lower = (int)floor(position);
        for (int j = 0; j < 2; ++j) {
            int band = lower + j;
            int valid = band >= 0 && band < MEL;
            s->mel_bin[i][j] = valid ? band : 0;
            s->mel_weight[i][j] = valid ? (float)(1.0 - fabs(position - band)) : 0.0f;
        }
    }
}

static void sift_down(float *values, int at, int count)
{
    float parent = values[at];
    for (int child = 2 * at + 1; child < count; child = 2 * at + 1) {
        if (child + 1 < count && values[child] < values[child + 1])
            ++child;
        if (parent >= values[child])
            break;
        values[at] = values[child];
        at = child;
    }
    values[at] = parent;
}

static float median_small(float *values, int count)
{
    for (int i = 1; i < count; ++i) {
        float v = values[i];
        int j = i;
        while (j > 0 && values[j - 1] > v) {
            values[j] = values[j - 1];
            --j;
        }
        values[j] = v;
    }
    return 0.5f * (values[(count - 1) / 2] + values[count / 2]);
}

static void mel_frame(r1_terminal_pcm *s, const int16_t *pcm, float *out)
{
    /* One half-length transform of interleaved even/odd real samples. */
    for (int i = 0; i < PACKED; ++i) {
        unsigned reversed = s->reversed[i];
        s->real[reversed] = 2 * i < WINDOW ? pcm[2 * i] * s->hann[2 * i] : 0.0f;
        s->imag[reversed] = 2 * i < WINDOW ? pcm[2 * i + 1] * s->hann[2 * i + 1] : 0.0f;
    }
    for (int size = 2; size <= PACKED; size *= 2) {
        int half = size / 2;
        int stride = FFT / size;
        for (int start = 0; start < PACKED; start += size) {
            for (int offset = 0; offset < half; ++offset) {
                int l = start + offset;
                int r = l + half;
                float wr = s->twiddle_real[stride * offset];
                float wi = s->twiddle_imag[stride * offset];
                float tr = wr * s->real[r] - wi * s->imag[r];
                float ti = wr * s->imag[r] + wi * s->real[r];
                s->real[r] = s->real[l] - tr;
                s->imag[r] = s->imag[l] - ti;
                s->real[l] += tr;
                s->imag[l] += ti;
            }
        }
    }
    memset(out, 0, MEL * sizeof(*out));
    /* DC and Nyquist have zero weight in the frozen Mel bank. */
    for (int i = 1; i < PACKED; ++i) {
        if (s->mel_weight[i][0] == 0.0f && s->mel_weight[i][1] == 0.0f)
            continue;
        int mirror = PACKED - i;
        float dr = s->real[i] - s->real[mirror];
        float di = s->imag[i] + s->imag[mirror];
        float wr = s->twiddle_real[i];
        float wi = s->twiddle_imag[i];
        float real = 0.5f * (s->real[i] + s->real[mirror] + wr * di + wi * dr);
        float imag = 0.5f * (s->imag[i] - s->imag[mirror] - wr * dr + wi * di);
        float power = real * real + imag * imag;
        out[s->mel_bin[i][0]] += power * s->mel_weight[i][0];
        out[s->mel_bin[i][1]] += power * s->mel_weight[i][1];
    }
    float sum = 0.0f;
    for (int i = 0; i < MEL; ++i) {
        out[i] = log1pf(out[i]);
        sum += out[i];
    }
    for (int i = 0; i < MEL; ++i)
        out[i] -= sum / MEL;
}

static float frame_rms(const int16_t *pcm)
{
    uint64_t power = 0;
    for (int n = 0; n < WINDOW; ++n) {
        int32_t x = pcm[n];
        power += (uint32_t)(x * x);
    }
    return sqrtf((float)power / WINDOW);
}

void r1_terminal_pcm_prepare_frame(r1_terminal_pcm *s, const int16_t pcm[WINDOW],
                                   r1_terminal_pcm_frame *frame)
{
    frame->rms = frame_rms(pcm);
    mel_frame(s, pcm, frame->mel);
}

static int estimate_end(r1_terminal_pcm *s, int frames, int end)
{
    memcpy(s->ordered_rms, s->rms, (size_t)frames * sizeof(float));
    int rank = 9 * (frames - 1);
    int lo = rank / 10;
    int hi = lo + (rank % 10 != 0);
    for (int i = frames / 2 - 1; i >= 0; --i)
        sift_down(s->ordered_rms, i, frames);
    for (int i = frames - 1; i >= lo && i > 0; --i) {
        float max = s->ordered_rms[0];
        s->ordered_rms[0] = s->ordered_rms[i];
        s->ordered_rms[i] = max;
        sift_down(s->ordered_rms, 0, i);
    }
    float p90 = s->ordered_rms[lo] + (s->ordered_rms[hi] - s->ordered_rms[lo]) * (rank % 10) / 10.0f;
    float limit = fmaxf(80.0f, p90 * 0.08f);
    for (int i = frames - 5; i >= 0; --i) {
        int candidate = (i + 3) * HOP + WINDOW / 2;
        if (candidate > end + 960)
            continue;
        if (candidate < end - 1280)
            break;
        int active = 0;
        for (int k = 0; k < 5; ++k)
            active += s->rms[i + k] > limit;
        if (active >= 4)
            return candidate;
    }
    return end;
}

static int frame_count(size_t count, size_t end)
{
    if (count <= WINDOW || count > R1_TERMINAL_PCM_MAX || end > count)
        return 0;
    return ((int)count - WINDOW - 1) / HOP + 1;
}

static int score_frames(r1_terminal_pcm *s, const int16_t *pcm,
    const r1_terminal_pcm_frame *head, int split, const r1_terminal_pcm_frame *tail,
    int frames, int end, float *score)
{
    for (int i = 0; i < frames; ++i) {
        if (pcm)
            s->rms[i] = frame_rms(pcm + i * HOP);
        else
            s->rms[i] = i < split ? head[i].rms : tail[i - split].rms;
    }
    int center = estimate_end(s, frames, end);
    int first = 0;
    int last = frames;
    while (first < last && first * HOP + WINDOW / 2 < end - 5280)
        ++first;
    while (first < last && (last - 1) * HOP + WINDOW / 2 > end + 1280)
        --last;
    if (last - first > R1_TERMINAL_SPECTRAL_FRAMES)
        return 0;
    for (int i = first; i < last; ++i) {
        int sample = i * HOP + WINDOW / 2;
        if (sample >= center - 3840 && sample < center + 320) {
            if (pcm)
                mel_frame(s, pcm + i * HOP, s->spectral[i - first]);
            else {
                const float *mel = i < split ? head[i].mel : tail[i - split].mel;
                memcpy(s->spectral[i - first], mel, sizeof(s->spectral[0]));
            }
        }
    }

    float scores[3];
    for (int view = 0; view < 3; ++view) {
        float value = bias;
        for (int group = 0; group < 3; ++group) {
            int begin = center + 640 * (view - 1) - 3200 + group * 960;
            int positions[6];
            int size = 0;
            for (int i = first; i < last; ++i) {
                int sample = i * HOP + WINDOW / 2;
                if (sample >= begin && sample < begin + 960)
                    positions[size++] = i - first;
            }
            if (!size)
                return 0;
            for (int band = 0; band < MEL; ++band) {
                float values[6];
                for (int j = 0; j < size; ++j)
                    values[j] = s->spectral[positions[j]][band];
                value += coefficients[group][band] * median_small(values, size);
            }
        }
        scores[view] = value;
    }
    *score = median_small(scores, 3);
    return 1;
}

int r1_terminal_pcm_score(r1_terminal_pcm *s, const int16_t *pcm, size_t count,
                          size_t acoustic_end, float *score)
{
    int frames = frame_count(count, acoustic_end);
    if (!s || !pcm || !score || !frames)
        return 0;
    return score_frames(s, pcm, NULL, 0, NULL, frames, (int)acoustic_end, score);
}

int r1_terminal_pcm_score_prepared(r1_terminal_pcm *s,
    const r1_terminal_pcm_frame *first, size_t first_count,
    const r1_terminal_pcm_frame *second, size_t second_count,
    size_t count, size_t acoustic_end, float *score)
{
    int frames = frame_count(count, acoustic_end);
    if (!s || !score || !frames || first_count > (size_t)frames ||
        second_count != (size_t)frames - first_count || (first_count && !first) ||
        (second_count && !second))
        return 0;
    return score_frames(s, NULL, first, (int)first_count, second, frames, (int)acoustic_end, score);
}
