#pragma once

#include <optional>

#include <Engine/Interface/ArraySizesForTOs.h>

#include "TOs.cuh"

class _CudaTOProvider
{
public:
    _CudaTOProvider();
    ~_CudaTOProvider() noexcept;

    TOs provideDataTO(ArraySizesForTOs const& requiredCapacity);
    void release();
    uint64_t getSizeOfMemory() const;

private:
    void extendCapacities(ArraySizesForTOs const& requiredCapacity);
    std::optional<TOs> _to;
};
