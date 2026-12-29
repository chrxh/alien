#pragma once

#include "Macros.cuh"

// Memory that is copied asynchronously to the host is available after the next event of the stream has finished
class CudaEvent
{
public:
    CudaEvent() { CHECK_FOR_DEVICE_ERRORS(cudaEventCreate(&_event)); }
    ~CudaEvent()
    {
        if (!CudaContextState::get().isInvalid()) {
            cudaEventDestroy(_event);
        }
    }

    CudaEvent(CudaEvent const&) = delete;
    CudaEvent& operator=(CudaEvent const&) = delete;

    void record(cudaStream_t stream) { CHECK_FOR_DEVICE_ERRORS(cudaEventRecord(_event, stream)); }
    bool isFinished() const { return cudaEventQuery(_event) != cudaErrorNotReady; }
    void wait() const { CHECK_FOR_DEVICE_ERRORS(cudaEventSynchronize(_event)); }

    // Both events have finished
    float getMillisecondsSince(CudaEvent const& earlierEvent) const
    {
        auto result = 0.0f;
        CHECK_FOR_DEVICE_ERRORS(cudaEventElapsedTime(&result, earlierEvent._event, _event));
        return result;
    }

private:
    cudaEvent_t _event = nullptr;
};
