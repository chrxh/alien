#pragma once

#include <emscripten/stack.h>

extern "C" void _emscripten_stack_restore(uintptr_t stackPointer);

// Threads of the browser build. A page has a single thread, therefore the threads of the program take turns: each one runs until it waits for
// something. Its WebAssembly stack is then suspended with JSPI, while the stack in the linear memory and the state of the exception handling
// are exchanged here.
namespace webgpu
{
    class ThreadState
    {
    public:
        ThreadState();
        void restore() const;

    private:
        uintptr_t _stackPointer = 0;
        void* _thread = nullptr;
        void* _caughtExceptions = nullptr;
        unsigned int _numUncaughtExceptions = 0;
    };

    // Each call that suspends the WebAssembly stack needs to be executed by this function
    template <typename Func>
    void suspend(Func const& func)
    {
        ThreadState state;
        func();
        state.restore();
    }
}
