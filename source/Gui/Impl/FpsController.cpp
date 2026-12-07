#include "FpsController.h"

#include <thread>

void FpsController::processForceFps(int fps)
{
    if (fps <= 0)
    {
        _lastCallTimepoint.reset();
        return;
    }
    if (_lastCallTimepoint)
    {
        std::this_thread::sleep_until(*_lastCallTimepoint + std::chrono::duration<double>(1.0 / fps));
    }
    _lastCallTimepoint = std::chrono::steady_clock::now();
}
