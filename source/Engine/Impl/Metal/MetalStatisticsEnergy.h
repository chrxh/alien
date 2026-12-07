#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <span>
#include <stdexcept>

#include "MetalStatisticsData.h"

namespace AlienMetal
{
    using StatisticsEnergy = std::array<UInt, STATISTICS_ENERGY_WORDS>;

    inline void addStatisticsEnergy(StatisticsEnergy& total, std::span<UInt const, STATISTICS_ENERGY_WORDS> value)
    {
        UInt64 carry = 0;
        for (std::size_t i = 0; i < total.size(); ++i)
        {
            auto sum = UInt64(total.at(i)) + value[i] + carry;
            total.at(i) = UInt(sum);
            carry = sum >> 32;
        }
        if (carry != 0)
        {
            throw std::overflow_error("Metal statistics energy accumulator overflowed");
        }
    }

    inline double statisticsEnergyToDouble(StatisticsEnergy const& value)
    {
        int highest = -1;
        for (int i = int(value.size()) - 1; i >= 0; --i)
        {
            if (auto word = value.at(std::size_t(i)); word != 0)
            {
                highest = i * 32 + 31 - std::countl_zero(word);
                break;
            }
        }
        if (highest < 0)
        {
            return 0;
        }
        auto bit = [&](int index)
        {
            return (value.at(std::size_t(index / 32)) & (UInt(1) << (index % 32))) != 0;
        };
        int shift = std::max(0, highest - 52);
        UInt64 significand = 0;
        for (int i = shift; i <= highest; ++i)
        {
            if (bit(i))
            {
                significand |= UInt64(1) << (i - shift);
            }
        }
        if (shift > 0 && bit(shift - 1))
        {
            bool sticky = false;
            for (int i = 0; i < shift - 1; ++i)
            {
                sticky |= bit(i);
            }
            if (sticky || (significand & 1) != 0)
            {
                ++significand;
            }
        }
        return std::ldexp(double(significand), shift - 149);
    }
}
