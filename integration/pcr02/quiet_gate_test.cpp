// Compile with the PCR02 AI adapter's wakeup_test/chenyf on the include path.
// No device, live audio or vendor session is needed.
#include "kws_quiet_gate.hpp"
#include <array>
#include <cstdlib>
#include <vector>

static void check(bool ok) { if (!ok) std::abort(); }

int main() {
    using Block = std::array<uint8_t, 1280>;
    Block noise{};
    for (unsigned i = 0; i < noise.size(); i += 2) noise[i] = 120;
    Block speech = noise;
    // A single 10 ms onset in a 40 ms block, including INT16_MIN.
    for (unsigned i = 1; i < 320; i += 2) speech[i] = 128;
    for (unsigned pause = 1; pause <= 120; ++pause) {
        KwsQuietGate gate;
        std::vector<unsigned> frames;
        auto feed = [&](const uint8_t *data, unsigned size, bool replay) {
            check(size == 1280);
            if (replay) check(data != noise.data());
            frames.push_back(data[0]);
            return true;
        };
        // A nonzero floor needs 25 observations. Sample 25 is quiet tick one.
        constexpr unsigned warm = 24 + 54;
        for (unsigned i = 0; i < warm + pause; ++i) {
            noise[0] = static_cast<uint8_t>(i);
            check(gate.submit(noise.data(), 1280, false, feed));
        }
        check(frames.size() == warm);
        check(gate.noiseLevel() >= 119 && gate.noiseLevel() <= 120);
        speech[0] = 255;
        check(gate.submit(speech.data(), 1280, false, feed));
        const unsigned replay = pause <= 8 ? pause : 6 + pause % 3;
        check(frames.size() == warm + 1 + replay && frames.back() == 255);
        check((pause - replay) % 3 == 0);
        for (unsigned i = 0; i < replay; ++i)
            check(frames[warm + i] == warm + pause - replay + i);
    }

    KwsQuietGate gate;
    Block zero{};
    unsigned fed = 0;
    auto count = [&](const uint8_t *, unsigned, bool) { ++fed; return true; };
    for (unsigned i = 0; i < 1500; ++i) check(gate.submit(zero.data(), 1280, false, count));
    check(fed == 54);
    check(gate.submit(zero.data(), 1280, true, count)); // VAD or continuous inference
    check(fed == 61);
    for (unsigned i = 0; i < 80; ++i) check(gate.submit(zero.data(), 1280, false, count));
    check(!gate.submit(zero.data(), 1280, true,
                       [](const uint8_t *, unsigned, bool replay) { check(replay); return false; }));
    gate.clear(); // feed failure, pause, input gap or session change
    check(gate.submit(zero.data(), 640, false,
                      [](const uint8_t *, unsigned n, bool replay) { return n == 640 && !replay; }));
    return 0;
}
