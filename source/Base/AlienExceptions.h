#pragma once

#include <functional>
#include <optional>
#include <stdexcept>
#include <string>

class AlienException : public std::runtime_error
{
public:
    explicit AlienException(std::string const& what);

    std::string const& getCallstack() const;

private:
    std::string _callstack;
};

class InitialCheckException : public AlienException
{
public:
    using AlienException::AlienException;
};

class MemoryAllocationException : public AlienException
{
public:
    explicit MemoryAllocationException(std::string const& what = "There is not enough GPU memory available for this operation.");
};

// Calls the function and returns the message for the user if the GPU memory or the main memory does not suffice
std::optional<std::string> catchMemoryError(std::function<void()> const& func);
