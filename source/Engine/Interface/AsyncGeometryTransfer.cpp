#include "AsyncGeometryTransfer.h"

#include <chrono>
#include <utility>

bool AsyncGeometryTransfer::start(int sessionId, GeometryRequest const& request, Producer producer)
{
    if (isPending())
    {
        return false;
    }
    if (!_buffers || _bufferSessionId != sessionId)
    {
        _buffers = _HostGeometryViewBuffers::create();
        _bufferSessionId = sessionId;
    }
    _pending = std::async(
        std::launch::async,
        [sessionId, request, buffers = _buffers, producer = std::move(producer)]
        {
            Result result{.sessionId = sessionId, .buffers = buffers};
            try
            {
                producer(buffers, request);
            }
            catch (...)
            {
                result.exception = std::current_exception();
            }
            return result;
        });
    return true;
}

bool AsyncGeometryTransfer::isPending() const
{
    return _pending.valid();
}

std::optional<AsyncGeometryTransfer::Result> AsyncGeometryTransfer::poll()
{
    if (!isPending() || _pending.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
    {
        return std::nullopt;
    }
    return _pending.get();
}

void AsyncGeometryTransfer::finish()
{
    if (isPending())
    {
        _pending.get();
    }
    _buffers.reset();
}
