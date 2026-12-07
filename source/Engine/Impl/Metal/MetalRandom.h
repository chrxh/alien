#pragma once

// PCG-XSH-RR 64/32, adapted from pcg-c-basic for C++ and Metal.
// Copyright 2014 Melissa O'Neill. Licensed under Apache-2.0; see external/pcg/LICENSE.txt.
// https://www.pcg-random.org/using-pcg-c-basic.html

#include "MetalTypes.h"

#ifdef __METAL_VERSION__
#define ALIEN_RANDOM_THREAD thread
#else
#define ALIEN_RANDOM_THREAD
#endif

namespace AlienMetal
{
    struct RandomState
    {
        UInt64 state;
        UInt64 increment;
    };

    inline UInt nextRandom(ALIEN_RANDOM_THREAD RandomState& random)
    {
        auto previous = random.state;
        random.state = previous * 6364136223846793005ull + random.increment;
        auto value = UInt(((previous >> 18u) ^ previous) >> 27u);
        auto rotation = UInt(previous >> 59u);
        return (value >> rotation) | (value << ((0u - rotation) & 31u));
    }

    inline RandomState makeRandom(UInt64 seed, UInt64 sequence)
    {
        RandomState result{0, (sequence << 1u) | 1u};
        nextRandom(result);
        result.state += seed;
        nextRandom(result);
        return result;
    }

    inline float randomUnit(ALIEN_RANDOM_THREAD RandomState& random)
    {
        return float(nextRandom(random) >> 8u) * (1.0f / 16777216.0f);
    }

    static_assert(sizeof(RandomState) == 16 && alignof(RandomState) == 8, "Random state layouts must match the host");
}

#undef ALIEN_RANDOM_THREAD
