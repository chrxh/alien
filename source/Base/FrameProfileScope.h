#pragma once

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string_view>

class FrameProfileScope
{
public:
    explicit FrameProfileScope(char const* stage)
        : _stage(stage)
        , _active(isEnabled())
        , _start(_active ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point())
    {}

    ~FrameProfileScope() { finish(); }
    FrameProfileScope(FrameProfileScope const&) = delete;
    FrameProfileScope& operator=(FrameProfileScope const&) = delete;

    void finish()
    {
        if (!_active) {
            return;
        }
        _active = false;
        auto end = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration<double, std::milli>(end - _start).count();
        if (elapsed >= 50) {
            std::clog << "gui_stage_profile stage=" << _stage << " elapsed_ms=" << elapsed
                      << " uptime_ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(end.time_since_epoch()).count() << '\n';
        }
    }

private:
    static bool isEnabled()
    {
        static auto const enabled = [] {
            auto value = std::getenv("ALIEN_GUI_PROFILE");
            return value != nullptr && std::string_view(value) == "1";
        }();
        return enabled;
    }

    char const* _stage;
    bool _active;
    std::chrono::steady_clock::time_point _start;
};
