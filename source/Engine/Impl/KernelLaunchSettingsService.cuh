#pragma once

#include <cstdint>
#include <vector>

#include <Base/Singleton.h>

#include <Engine/Interface/KernelLaunchSettings.h>

class KernelLaunchSettingsService
{
    MAKE_SINGLETON(KernelLaunchSettingsService);

public:
    KernelLaunchSettings deriveFromDevice(int deviceNumber) const;

    // Number of blocks for the kernels that process the entities, at most launchSettings.numBlocks
    int calcNumBlocksForEntities(KernelLaunchSettings const& launchSettings, uint64_t numEntities) const;

    // Resident warps per multiprocessor for 1, 2, ... MAX_FLUID_WARPS_PER_BLOCK warps per block
    std::vector<int> calcFluidResidentWarps() const;

private:
    int calcNumBlocks(int multiProcessorCount) const;
    int calcFluidWarpsPerBlock() const;
};
