#include "AlienExceptions.h"

#include <new>

#include "Callstack.h"

AlienException::AlienException(std::string const& what)
    : std::runtime_error(what)
    , _callstack(Callstack::capture(1))
{}

std::string const& AlienException::getCallstack() const
{
    return _callstack;
}

MemoryAllocationException::MemoryAllocationException(std::string const& what)
    : AlienException(what)
{}

std::optional<std::string> catchMemoryError(std::function<void()> const& func)
{
    try {
        func();
        return std::nullopt;
    } catch (MemoryAllocationException const& exception) {
        return exception.what();
    } catch (std::bad_alloc const&) {
        return "There is not enough main memory available for this operation.";
    }
}
