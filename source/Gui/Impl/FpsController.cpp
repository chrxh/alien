#include "FpsController.h"

#ifdef __EMSCRIPTEN__
#include <thread>
#endif

void FpsController::processForceFps(int fps)
{
    auto callTimepoint = std::chrono::steady_clock::now();
    if (_lastCallTimepoint) {
        auto desiredDuration = std::chrono::milliseconds(1000 / fps);
        auto actualDuration = std::chrono::duration_cast<std::chrono::milliseconds>(callTimepoint - *_lastCallTimepoint);
        auto remainingTime = desiredDuration - actualDuration;
#ifdef __EMSCRIPTEN__
        // The browser determines when the next frame starts, frames are skipped if this is too early by more than half a frame
        auto constexpr HalfFrameDuration = std::chrono::milliseconds(8);
        if (remainingTime > HalfFrameDuration) {
            std::this_thread::sleep_for(remainingTime - HalfFrameDuration);
        }
        remainingTime = std::chrono::milliseconds(0);
#endif
        if (remainingTime.count() > 0) {
            while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - callTimepoint) < remainingTime) {
            }
        }
    }
    _lastCallTimepoint = std::chrono::steady_clock::now();
}
