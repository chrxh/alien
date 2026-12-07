#pragma once

#include <exception>
#include <functional>
#include <optional>
#include <future>

#include "GeometryBuffers.h"

// The consumer calls these methods and consumes each result before starting another transfer. The producer fills host buffers only.
class AsyncGeometryTransfer
{
public:
    using Producer = std::function<void(GeometryBuffers const&, GeometryRequest const&)>;

    struct Result
    {
        int sessionId;
        GeometryBuffers buffers;
        std::exception_ptr exception;
    };

    bool start(int sessionId, GeometryRequest const& request, Producer producer);
    bool isPending() const;
    std::optional<Result> poll();
    void finish();

private:
    GeometryBuffers _buffers;
    int _bufferSessionId = -1;
    std::future<Result> _pending;
};
