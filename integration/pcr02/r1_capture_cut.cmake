# Private AiAudioCapture translation unit for the single-instance SHM test.
set(capture_file "${ai}/ai_audio_capture.cpp")
if(NOT CMAKE_SCRIPT_MODE_FILE)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${capture_file}")
endif()
file(SHA256 "${capture_file}" capture_hash)
if(NOT capture_hash STREQUAL "7ce03934a15c12337f70c8f6659b4b8ad98e1cc308a016e074ddfacf7ac69cd1")
  message(FATAL_ERROR "Unreviewed AiAudioCapture implementation")
endif()
file(READ "${capture_file}" capture_body)
string(REPLACE "    m_capturing = true;" "" capture_body "${capture_body}")
string(REPLACE "    AC_LOGI(\"Capture started\");" [=[
    // Lifecycle operations are serialized by the caller. Keep the subscriber
    // attached, even when stopped, to preserve the shared poller registration.
    auto pool = common::FramePoolRegistry::instance().attach(common::ChannelList::channel_audio_pcm_);
    if (!pool) {
        AC_LOGE("No capture pool");
        return;
    }
    const auto floor = pool->attachSubscriber();
    pool->unsubscribe(floor);
    captureCutMs.store(testCaptureNowMs.load());
    captureFloor.store(floor);
    m_capturing = true;
    AC_LOGI("Capture started");]=] capture_body "${capture_body}")
if(PCR02_CAPTURE_DISPATCH)
  string(REPLACE [=[                std::lock_guard<std::mutex> lock(m_callbackMutex);
                if (m_callback)
                    m_callback(view.data(), view.size());]=] [=[                if (captureTimeAllowed(view))
                    captureDispatch().offer(view.seq(), view.data(), view.size());]=] capture_body "${capture_body}")
  if(NOT capture_body MATCHES "captureDispatch[(][)].offer")
    message(FATAL_ERROR "Missing capture dispatch hook")
  endif()
  string(REPLACE "static AiAudioCapture instance;" [=[(void)captureDispatch();
    static AiAudioCapture instance;]=] capture_body "${capture_body}")
  string(REPLACE "m_initialized = true;" [=[try {
        captureDispatch().open([this](uint64_t id, const void *data, size_t size) {
            std::lock_guard<std::mutex> lock(m_callbackMutex);
            if (m_capturing && captureDispatch().current(id) && m_callback)
                m_callback(data, size);
        });
    } catch (const std::system_error &) {
        return -1;
    }
    m_initialized = true;]=] capture_body "${capture_body}")
  string(REPLACE "m_initialized = false;" "captureDispatch().close();\n    m_initialized = false;" capture_body "${capture_body}")
  string(REPLACE "m_capturing = true;" "captureDispatch().begin(floor);\n    m_capturing = true;" capture_body "${capture_body}")
  string(REPLACE "m_capturing = false;" "m_capturing = false;\n    captureDispatch().stop();" capture_body "${capture_body}")
  string(REPLACE "m_callback = std::move(callback);" "captureDispatch().replace();\n    m_callback = std::move(callback);" capture_body "${capture_body}")
  string(PREPEND capture_body [=[
#include "capture_dispatch.hpp"
#include <system_error>
pcr02::CaptureDispatch &captureDispatch() {
    static pcr02::CaptureDispatch dispatch;
    return dispatch;
}
]=])
else()
string(REPLACE "                if (m_callback)" [=[
                // Check after waiting on callback replacement. No attempt to
                // cancel a send that has already passed this admission point.
                if (m_capturing && view.seq() > captureFloor.load() &&
                    captureTimeAllowed(view) && m_callback)]=]
  capture_body "${capture_body}")
endif()
set(capture_source "${CMAKE_CURRENT_BINARY_DIR}/cut_capture.cpp")
file(WRITE "${capture_source}" [=[
#include <atomic>
#include <cstdint>
#include "frame_pool.h"
#include "pcr02_pcm_stamp.hpp"
// Synthetic monotonic domain supplied by the isolated publisher. Zero
// selects the sequence-only control for tests without capture metadata.
extern std::atomic<std::uint64_t> testCaptureNowMs;
namespace {
std::atomic<std::uint64_t> captureFloor{0}, captureCutMs{0};
bool captureTimeAllowed(const common::FrameView &view) {
    const auto cut = captureCutMs.load();
    if (!cut) return true;
    pcr02::PcmStamp stamp{};
    return pcr02::read_pcm_stamp(view, stamp) &&
           stamp.capture_ms > cut && stamp.capture_ms <= testCaptureNowMs.load();
}
}
]=] "${capture_body}")
