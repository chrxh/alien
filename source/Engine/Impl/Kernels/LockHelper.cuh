#pragma once

#include "Base.cuh"

class LockHelper
{
public:
    // Executes the function while the lock is held. In a browser it has to run within the waiting loop, otherwise the threads may block each other.
    template <typename Lockable, typename Function>
    __device__ __inline__ static void executeLocked(Lockable& lockable, Function const& function)
    {
#ifdef USE_WEBGPU
        for (int attempt = 0, done = 0; gpu_opaque(done) == 0; ++attempt) {
            if (lockable.tryLock()) {
                function();
                __threadfence();
                lockable.releaseLock();
                done = 1;
            } else {
                gpu_waitForLock(attempt);
            }
        }
#else
        lockable.getLock();
        function();
        lockable.releaseLock();
#endif
    }
};
