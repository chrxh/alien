#pragma once

#include <functional>
#include <optional>
#include <string>

class ExceptionHelper
{
public:
    // Calls the function and returns the message for the user if the GPU memory or the main memory does not suffice
    static std::optional<std::string> catchMemoryError(std::function<void()> const& func);
};
