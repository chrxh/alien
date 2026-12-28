#include "ExceptionHelper.h"

#include <new>

#include "AlienExceptions.h"

std::optional<std::string> ExceptionHelper::catchMemoryError(std::function<void()> const& func)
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
