#pragma once

#include <algorithm>

#include <Engine/Impl/Kernels/Base.cuh>

class PropagationHelper
{
public:
    // Launches steps until one of them changes nothing. Each step receives its number and has to write it to lastChangingStep if it changes something.
    // Waiting for the result takes longer than a step, so that the number of steps between two checks increases.
    template <typename LaunchStepFunc>
    static void launchUntilUnchanged(int* lastChangingStep, LaunchStepFunc const& launchStep)
    {
        setValueToDevice(lastChangingStep, 0);
        auto step = 0;
        auto numStepsUntilCheck = 1;
        do {
            for (int i = 0; i < numStepsUntilCheck; ++i) {
                launchStep(++step);
            }
            numStepsUntilCheck = std::min(numStepsUntilCheck * 2, MaxStepsUntilCheck);
            cudaDeviceSynchronize();
        } while (copyToHost(lastChangingStep) == step);
    }

private:
    static auto constexpr MaxStepsUntilCheck = 16;
};
