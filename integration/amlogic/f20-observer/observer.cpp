#include "common/transport/channel_list.h"
#include "common/transport/transport.h"
#include "proto/sensor_info.pb.h"

#include <openssl/evp.h>

#include <array>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace {

using Event = proto::sensor_info::AudioWakeEvent;

uint64_t clockNs(clockid_t clock) {
    timespec value{};
    if (clock_gettime(clock, &value) != 0)
        throw std::runtime_error("cannot read device clock");
    return static_cast<uint64_t>(value.tv_sec) * 1000000000 + value.tv_nsec;
}

uint64_t number(std::string_view text) {
    uint64_t value{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::runtime_error("invalid numeric field");
    return value;
}

std::string executableDigest(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!file || !context || EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("cannot open or hash the Sensor executable");
    std::array<char, 65536> buffer{};
    while (file.read(buffer.data(), buffer.size()) || file.gcount()) {
        if (EVP_DigestUpdate(context.get(), buffer.data(), static_cast<size_t>(file.gcount())) != 1)
            throw std::runtime_error("cannot hash the Sensor executable");
    }
    std::array<unsigned char, 32> digest{};
    unsigned length{};
    if (file.bad() || !file.eof() || EVP_DigestFinal_ex(context.get(), digest.data(), &length) != 1 ||
        length != digest.size())
        throw std::runtime_error("incomplete Sensor executable hash");
    std::ostringstream hex;
    for (auto byte : digest)
        hex << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(byte);
    return hex.str();
}

struct Usage {
    uint64_t user, system, start, rss;
};

Usage usage(const std::string &path) {
    std::ifstream stat(path, std::ios::binary);
    const std::string record{std::istreambuf_iterator<char>(stat), {}};
    const auto close = record.rfind(')');
    if (close == std::string::npos)
        throw std::runtime_error("cannot read Sensor process counters");
    std::istringstream tail(record.substr(close + 1));
    std::array<std::string, 22> fields;
    for (auto &field : fields)
        if (!(tail >> field))
            throw std::runtime_error("incomplete Sensor process counters");
    return {number(fields[11]), number(fields[12]), number(fields[19]), number(fields[21])};
}

struct Sequence {
    uint64_t previous{}, segment{}, missed{}, received{};
};

void resourceRow(const Usage &current, uint64_t monotonic, uint64_t realtime) {
    std::cout << "{\"type\":\"resource\",\"monotonic_ns\":" << monotonic << ",\"realtime_ns\":" << realtime
              << ",\"user_ticks\":" << current.user << ",\"system_ticks\":" << current.system
              << ",\"rss_pages\":" << current.rss << "}\n";
}

void observe(const std::string &wire, Sequence &state, uint64_t monotonic, uint64_t realtime) {
    Event event;
    if (!event.ParseFromString(wire))
        throw std::runtime_error("malformed wake event");
    const auto word = event.keyword();
    const auto sequence = event.header().sequence();
    if ((word != Event::NI_HAO_XIAO_WO && word != Event::XIAO_WO_XIAO_WO) ||
        event.result() != Event::DETECTED || !event.header().timestamp() || !sequence ||
        sequence <= state.previous || event.segment() < state.segment || event.sample_rate_hz() != 16000 ||
        !event.dependency_end_sample() || event.dependency_end_sample() > event.delivery_end_sample())
        throw std::runtime_error("unexpected wake event identity or sample clock");
    if (state.received)
        state.missed += sequence - state.previous - 1;
    state.previous = sequence;
    state.segment = event.segment();
    ++state.received;
    std::cout << "{\"type\":\"wake\",\"monotonic_ns\":" << monotonic << ",\"realtime_ns\":" << realtime
              << ",\"publish_unix_us\":" << event.header().timestamp() << ",\"sequence\":" << sequence
              << ",\"segment\":" << event.segment() << ",\"word\":" << word
              << ",\"dependency_end_sample\":" << event.dependency_end_sample()
              << ",\"delivery_end_sample\":" << event.delivery_end_sample()
              << ",\"capture_packet_ms\":" << event.capture_packet_ms() << "}\n";
}

void record(uint64_t pid, uint64_t seconds, const std::string &expected) {
    if (!pid || !seconds || seconds > 86400)
        throw std::runtime_error("invalid PID or observation duration");
    const auto directory = "/proc/" + std::to_string(pid);
    const auto exe = directory + "/exe";
    const auto statPath = directory + "/stat";
    const auto start = usage(statPath);
    struct stat identity{};
    if (stat(exe.c_str(), &identity) != 0 || executableDigest(exe) != expected)
        throw std::runtime_error("Sensor PID executable does not match the expected SHA-256");
    const auto checkedUsage = [&] {
        auto info = usage(statPath);
        struct stat same{};
        if (info.start != start.start || stat(exe.c_str(), &same) != 0 ||
            same.st_dev != identity.st_dev || same.st_ino != identity.st_ino)
            throw std::runtime_error("Sensor process or executable changed during observation");
        return info;
    };
    const long ticks = sysconf(_SC_CLK_TCK), page = sysconf(_SC_PAGESIZE);
    if (ticks <= 0 || page <= 0)
        throw std::runtime_error("cannot read device resource clock");
    checkedUsage();
    auto transport = common::makeTransport(common::TransportKind::Process, "f20-wakeup-observer");
    common::Subscriber subscriber(*transport, common::ChannelList::channel_sensor_,
                                  common::ChannelList::topic_sensor_audio_wakeup_);
    constexpr uint64_t second = 1000000000;
    const auto opened = clockNs(CLOCK_MONOTONIC);
    auto next = opened + second;
    const auto deadline = opened + seconds * second;
    std::cout << "{\"type\":\"begin\",\"sensor_pid\":" << pid << ",\"proc_start_ticks\":" << start.start
              << ",\"clock_ticks_per_second\":" << ticks << ",\"page_size_bytes\":" << page
              << ",\"sensor_sha256\":\"" << expected << "\"}\n";
    const auto initial = checkedUsage();
    resourceRow(initial, opened, clockNs(CLOCK_REALTIME));
    Sequence state;
    while (clockNs(CLOCK_MONOTONIC) < deadline) {
        const auto wire = subscriber.pollReceive(100);
        const auto monotonic = clockNs(CLOCK_MONOTONIC);
        const auto realtime = clockNs(CLOCK_REALTIME);
        if (wire)
            observe(*wire, state, monotonic, realtime);
        if (monotonic >= next) {
            resourceRow(checkedUsage(), monotonic, realtime);
            next = monotonic + second;
        }
    }
    const auto finish = checkedUsage();
    const auto monotonic = clockNs(CLOCK_MONOTONIC);
    const auto realtime = clockNs(CLOCK_REALTIME);
    if (executableDigest(exe) != expected)
        throw std::runtime_error("Sensor executable contents changed during observation");
    checkedUsage();
    resourceRow(finish, monotonic, realtime);
    std::cout << "{\"type\":\"complete\",\"received\":" << state.received
              << ",\"sequence_gaps\":" << state.missed << "}\n";
}

void selfTest() {
    Event event;
    event.set_result(Event::DETECTED);
    event.set_keyword(Event::XIAO_WO_XIAO_WO);
    event.mutable_header()->set_timestamp(101);
    event.mutable_header()->set_sequence(1);
    event.set_sample_rate_hz(16000);
    event.set_dependency_end_sample(320);
    event.set_delivery_end_sample(640);
    Sequence sequence;
    observe(event.SerializeAsString(), sequence, 200, 300);
    event.mutable_header()->set_sequence(3);
    observe(event.SerializeAsString(), sequence, 400, 500);
    if (sequence.received != 2 || sequence.missed != 1 || !usage("/proc/self/stat").start ||
        executableDigest("/proc/self/exe").size() != 64)
        throw std::runtime_error("observer self-test failed");
    event.mutable_header()->set_sequence(4);
    event.set_dependency_end_sample(641);
    try {
        observe(event.SerializeAsString(), sequence, 600, 700);
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("observer accepted a noncausal event");
}

} // namespace

int main(int argc, char **argv) {
    std::cout << std::unitbuf;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            selfTest();
        } else if (argc == 4) {
            record(number(argv[1]), number(argv[2]), argv[3]);
        } else {
            std::cerr << "Usage: f20_wakeup_observer SENSOR_PID SECONDS SENSOR_SHA256\n";
            return 2;
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
