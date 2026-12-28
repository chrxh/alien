#pragma once

#include "Base.cuh"

class LockHelper
{
public:
    // Executes the function while the lock is held. On WebGPU the critical section is part of the waiting loop: the invocations of a
    // subgroup may leave a loop only together, so the owner of the lock would otherwise wait for those that try to get it. For the same
    // reason both branches have to meet before the end of the loop is checked. Otherwise the waiting invocations may never let the owner run.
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
