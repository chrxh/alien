#include "Threads.h"

#include <cstdlib>
#include <ctime>
#include <cerrno>
#include <pthread.h>

#include <emscripten.h>

EM_JS_DEPS(threads, "$getWasmTableEntry,$stackRestore");

using ThreadFunction = void (*)(void*);

// clang-format off
EM_ASYNC_JS(void, threads_sleep, (double milliseconds), {
    await new Promise(resolve => setTimeout(resolve, milliseconds));
});

// Messages are delivered without the minimum delay of timers
EM_ASYNC_JS(void, threads_yield, (), {
    let channel = globalThis.alienYieldChannel;
    if (!channel) {
        channel = globalThis.alienYieldChannel = new MessageChannel();
        channel.waiting = [];
        channel.port1.onmessage = () => channel.waiting.shift()();
    }
    await new Promise(resolve => {
        channel.waiting.push(resolve);
        channel.port2.postMessage(0);
    });
});

// Returns 0 after a timeout
EM_ASYNC_JS(int, threads_wait, (void* address, double timeoutInMilliseconds), {
    const waiting = globalThis.alienWaitingThreads ??= new Map();
    return await new Promise(resolve => {
        if (!waiting.has(address)) {
            waiting.set(address, []);
        }
        const queue = waiting.get(address);
        queue.push(resolve);
        if (timeoutInMilliseconds >= 0) {
            setTimeout(() => {
                const index = queue.indexOf(resolve);
                if (index >= 0) {
                    queue.splice(index, 1);
                    resolve(0);
                }
            }, timeoutInMilliseconds);
        }
    });
});

EM_JS(void, threads_wake, (void* address, int all), {
    const queue = globalThis.alienWaitingThreads?.get(address);
    while (queue?.length) {
        queue.shift()(1);
        if (!all) {
            break;
        }
    }
    if (queue?.length === 0) {
        globalThis.alienWaitingThreads.delete(address);
    }
});

EM_JS(void, threads_start, (ThreadFunction entry, void* thread, void* stackTop, ThreadFunction finish, void* idleStackTop), {
    const run = WebAssembly.promising(getWasmTableEntry(entry));
    setTimeout(async () => {
        stackRestore(stackTop);
        await run(thread);
        stackRestore(idleStackTop);
        getWasmTableEntry(finish)(thread);
    });
});
// clang-format on

namespace
{
    auto constexpr StackSize = size_t(2) * 1024 * 1024;
    auto constexpr IdleStackSize = size_t(256) * 1024;

    struct Thread
    {
        void* (*function)(void*) = nullptr;
        void* argument = nullptr;
        void* result = nullptr;
        void* stack = nullptr;
        bool finished = false;
        bool detached = false;
    };
    Thread mainThread;
    Thread* currentThread = &mainThread;

    // Event handlers of the page use this stack after a thread has ended
    alignas(16) char idleStack[IdleStackSize];

    // Lies in the memory of a pthread_mutex_t, whose static initializers are zero apart from the type
    struct Mutex
    {
        int type;
        Thread* owner;
        int count;
        int numWaiting;
    };
    static_assert(sizeof(Mutex) <= sizeof(pthread_mutex_t));

    Mutex& toMutex(pthread_mutex_t* mutex)
    {
        return *reinterpret_cast<Mutex*>(mutex);
    }

    bool tryLock(Mutex& mutex)
    {
        if (!mutex.owner || (mutex.owner == currentThread && mutex.type == PTHREAD_MUTEX_RECURSIVE)) {
            mutex.owner = currentThread;
            ++mutex.count;
            return true;
        }
        return false;
    }

    bool wait(void* address, double timeoutInMilliseconds = -1.0)
    {
        auto result = 0;
        webgpu::suspend([&] { result = threads_wait(address, timeoutInMilliseconds); });
        return result != 0;
    }

    void runThread(void* parameter)
    {
        auto thread = static_cast<Thread*>(parameter);
        currentThread = thread;
        thread->result = thread->function(thread->argument);
    }

    void finishThread(void* parameter)
    {
        auto thread = static_cast<Thread*>(parameter);
        std::free(thread->stack);
        thread->stack = nullptr;
        thread->finished = true;
        if (thread->detached) {
            delete thread;
        } else {
            threads_wake(thread, 1);
        }
    }

    double calcRemainingMilliseconds(clockid_t clock, timespec const* time)
    {
        timespec now;
        clock_gettime(clock, &now);
        auto result = static_cast<double>(time->tv_sec - now.tv_sec) * 1000.0 + static_cast<double>(time->tv_nsec - now.tv_nsec) / 1000000.0;
        return result > 0.0 ? result : 0.0;
    }

    int waitForCondition(pthread_cond_t* condition, pthread_mutex_t* mutex, double timeoutInMilliseconds);
}

/************************************************************************/
/* State of a thread                                                    */
/************************************************************************/
namespace __cxxabiv1
{
    struct __cxa_eh_globals
    {
        void* caughtExceptions;
        unsigned int uncaughtExceptions;
    };
    extern "C" __cxa_eh_globals* __cxa_get_globals();
}

webgpu::ThreadState::ThreadState()
    : _stackPointer(emscripten_stack_get_current())
    , _thread(currentThread)
{
    auto& globals = *__cxxabiv1::__cxa_get_globals();
    _caughtExceptions = globals.caughtExceptions;
    _numUncaughtExceptions = globals.uncaughtExceptions;
    globals = {};
}

void webgpu::ThreadState::restore() const
{
    _emscripten_stack_restore(_stackPointer);
    currentThread = static_cast<Thread*>(_thread);
    *__cxxabiv1::__cxa_get_globals() = {_caughtExceptions, _numUncaughtExceptions};
}

/************************************************************************/
/* Replacements for the functions of the C library, see WebGpu.cmake    */
/************************************************************************/
extern "C" {
void __wrap_emscripten_thread_sleep(double milliseconds)
{
    webgpu::suspend([&] { threads_sleep(milliseconds); });
}

int __wrap_sched_yield()
{
    webgpu::suspend([] { threads_yield(); });
    return 0;
}

int __wrap_pthread_create(pthread_t* result, pthread_attr_t const*, void* (*function)(void*), void* argument)
{
    auto stack = std::aligned_alloc(16, StackSize);
    if (!stack) {
        return EAGAIN;
    }
    auto thread = new Thread{.function = function, .argument = argument, .stack = stack};
    *result = reinterpret_cast<pthread_t>(thread);
    threads_start(runThread, thread, static_cast<char*>(thread->stack) + StackSize, finishThread, idleStack + IdleStackSize);
    return 0;
}

int __wrap_pthread_join(pthread_t handle, void** result)
{
    auto thread = reinterpret_cast<Thread*>(handle);
    while (!thread->finished) {
        wait(thread);
    }
    if (result) {
        *result = thread->result;
    }
    delete thread;
    return 0;
}

int __wrap_pthread_detach(pthread_t handle)
{
    auto thread = reinterpret_cast<Thread*>(handle);
    if (thread->finished) {
        delete thread;
    } else {
        thread->detached = true;
    }
    return 0;
}

int __wrap_pthread_mutex_init(pthread_mutex_t* mutex, pthread_mutexattr_t const* attributes)
{
    auto type = PTHREAD_MUTEX_DEFAULT;
    if (attributes) {
        pthread_mutexattr_gettype(attributes, &type);
    }
    toMutex(mutex) = Mutex{.type = type};
    return 0;
}

int __wrap_pthread_mutex_lock(pthread_mutex_t* handle)
{
    auto& mutex = toMutex(handle);
    while (!tryLock(mutex)) {
        ++mutex.numWaiting;
        wait(handle);
        --mutex.numWaiting;
    }
    return 0;
}

int __wrap_pthread_mutex_trylock(pthread_mutex_t* handle)
{
    return tryLock(toMutex(handle)) ? 0 : EBUSY;
}

int __wrap_pthread_mutex_timedlock(pthread_mutex_t* handle, timespec const* time)
{
    auto& mutex = toMutex(handle);
    while (!tryLock(mutex)) {
        ++mutex.numWaiting;
        auto woken = wait(handle, calcRemainingMilliseconds(CLOCK_REALTIME, time));
        --mutex.numWaiting;
        if (!woken) {
            return ETIMEDOUT;
        }
    }
    return 0;
}

int __wrap_pthread_mutex_unlock(pthread_mutex_t* handle)
{
    auto& mutex = toMutex(handle);
    if (--mutex.count == 0) {
        mutex.owner = nullptr;
        if (mutex.numWaiting > 0) {
            threads_wake(handle, 0);
        }
    }
    return 0;
}

int __wrap_pthread_cond_wait(pthread_cond_t* condition, pthread_mutex_t* mutex)
{
    return waitForCondition(condition, mutex, -1.0);
}

int __wrap_pthread_cond_timedwait(pthread_cond_t* condition, pthread_mutex_t* mutex, timespec const* time)
{
    return waitForCondition(condition, mutex, calcRemainingMilliseconds(CLOCK_REALTIME, time));
}

int __wrap_pthread_cond_signal(pthread_cond_t* condition)
{
    threads_wake(condition, 0);
    return 0;
}

int __wrap_pthread_cond_broadcast(pthread_cond_t* condition)
{
    threads_wake(condition, 1);
    return 0;
}
}

namespace
{
    int waitForCondition(pthread_cond_t* condition, pthread_mutex_t* mutex, double timeoutInMilliseconds)
    {
        __wrap_pthread_mutex_unlock(mutex);
        auto woken = wait(condition, timeoutInMilliseconds);
        __wrap_pthread_mutex_lock(mutex);
        return woken ? 0 : ETIMEDOUT;
    }
}
