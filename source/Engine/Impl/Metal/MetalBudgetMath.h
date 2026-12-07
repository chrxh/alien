#pragma once

#include "MetalTypes.h"

#ifndef __METAL_VERSION__
#include <bit>
#endif

namespace AlienMetal
{
    // The external-energy ledger uses nonnegative IEEE 754 values and round-to-nearest-even arithmetic.
    inline UInt64 budgetShiftRightJam(UInt64 value, UInt shift)
    {
        if (shift == 0)
        {
            return value;
        }
        if (shift >= 64)
        {
            return value != 0 ? 1 : 0;
        }
        return (value >> shift) | ((value << (64 - shift)) != 0 ? 1 : 0);
    }

    inline UInt64 budgetRoundShiftRight(UInt64 value, UInt shift)
    {
        if (shift == 0)
        {
            return value;
        }
        if (shift >= 64)
        {
            return 0;
        }
        auto result = value >> shift;
        auto remainder = value & ((UInt64(1) << shift) - 1);
        auto halfway = UInt64(1) << (shift - 1);
        return result + (remainder > halfway || (remainder == halfway && (result & 1)) ? 1 : 0);
    }

    inline UInt64 budgetPackDouble(UInt64 extended, UInt exponent)
    {
        auto fraction = extended >> 3;
        auto remainder = extended & 7;
        if (remainder > 4 || (remainder == 4 && (fraction & 1)))
        {
            ++fraction;
        }
        if (fraction >= (UInt64(1) << 53))
        {
            fraction >>= 1;
            ++exponent;
        }
        if (exponent >= 2047)
        {
            return UInt64(0x7ff0000000000000ull);
        }
        if (exponent == 1 && fraction < (UInt64(1) << 52))
        {
            exponent = 0;
        }
        return (UInt64(exponent) << 52) | (fraction & UInt64(0x000fffffffffffffull));
    }

    inline UInt64 budgetAdd(UInt64 first, UInt64 second)
    {
        if (first < second)
        {
            auto temporary = first;
            first = second;
            second = temporary;
        }
        auto firstExponent = UInt((first >> 52) & 2047);
        auto secondExponent = UInt((second >> 52) & 2047);
        if (firstExponent == 2047)
        {
            return first;
        }
        auto firstFraction = (first & UInt64(0x000fffffffffffffull)) | (firstExponent != 0 ? UInt64(1) << 52 : 0);
        auto secondFraction = (second & UInt64(0x000fffffffffffffull)) | (secondExponent != 0 ? UInt64(1) << 52 : 0);
        firstExponent = firstExponent != 0 ? firstExponent : 1;
        secondExponent = secondExponent != 0 ? secondExponent : 1;
        auto sum = (firstFraction << 3) + budgetShiftRightJam(secondFraction << 3, firstExponent - secondExponent);
        if (sum >= (UInt64(1) << 56))
        {
            sum = budgetShiftRightJam(sum, 1);
            ++firstExponent;
        }
        return budgetPackDouble(sum, firstExponent);
    }

    inline UInt64 budgetSubtract(UInt64 first, UInt64 second)
    {
        if (first <= second)
        {
            return 0;
        }
        auto firstExponent = UInt((first >> 52) & 2047);
        auto secondExponent = UInt((second >> 52) & 2047);
        auto firstFraction = (first & UInt64(0x000fffffffffffffull)) | (firstExponent != 0 ? UInt64(1) << 52 : 0);
        auto secondFraction = (second & UInt64(0x000fffffffffffffull)) | (secondExponent != 0 ? UInt64(1) << 52 : 0);
        firstExponent = firstExponent != 0 ? firstExponent : 1;
        secondExponent = secondExponent != 0 ? secondExponent : 1;
        auto difference = (firstFraction << 3) - budgetShiftRightJam(secondFraction << 3, firstExponent - secondExponent);
        while (difference < (UInt64(1) << 55) && firstExponent > 1)
        {
            difference <<= 1;
            --firstExponent;
        }
        return budgetPackDouble(difference, firstExponent);
    }

    inline UInt64 budgetFromFloatBits(UInt value)
    {
        auto exponent = (value >> 23) & 255;
        auto fraction = value & 0x007fffffu;
        if (exponent == 255)
        {
            return UInt64(0x7ff0000000000000ull) | (UInt64(fraction) << 29);
        }
        if (exponent != 0)
        {
            return (UInt64(exponent + 896) << 52) | (UInt64(fraction) << 29);
        }
        if (fraction == 0)
        {
            return 0;
        }
        UInt bit = 0;
        for (auto remaining = fraction; remaining > 1; remaining >>= 1)
        {
            ++bit;
        }
        return (UInt64(bit + 874) << 52) | ((UInt64(fraction) - (UInt64(1) << bit)) << (52 - bit));
    }

    inline UInt budgetToFloatBits(UInt64 value)
    {
        auto exponent = UInt((value >> 52) & 2047);
        auto fraction = (value & UInt64(0x000fffffffffffffull)) | (exponent != 0 ? UInt64(1) << 52 : 0);
        if (exponent == 2047)
        {
            return 0x7f800000u;
        }
        auto floatExponent = int(exponent != 0 ? exponent : 1) - 896;
        if (floatExponent >= 255)
        {
            return 0x7f800000u;
        }
        if (floatExponent <= 0)
        {
            return UInt(budgetRoundShiftRight(fraction, UInt(30 - floatExponent)));
        }
        auto rounded = budgetRoundShiftRight(fraction, 29);
        if (rounded >= (UInt64(1) << 24))
        {
            rounded >>= 1;
            ++floatExponent;
        }
        return (UInt(floatExponent) << 23) | (UInt(rounded) & 0x007fffffu);
    }

    inline UInt64 budgetFromFloat(float value)
    {
#ifdef __METAL_VERSION__
        return budgetFromFloatBits(as_type<UInt>(value));
#else
        return budgetFromFloatBits(std::bit_cast<UInt>(value));
#endif
    }

    inline float budgetToFloat(UInt64 value)
    {
#ifdef __METAL_VERSION__
        return as_type<float>(budgetToFloatBits(value));
#else
        return std::bit_cast<float>(budgetToFloatBits(value));
#endif
    }
}
