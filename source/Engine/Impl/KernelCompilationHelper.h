#pragma once

// CUDA kernels are compiled in advance, a browser compiles them after the start of the application
class KernelCompilationHelper
{
public:
    static float getProgress();  // Lies between 0 and 1
    static bool isFinishedForDisplay();
    static bool isFinishedForSimulation();
};
