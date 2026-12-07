#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace AlienMetal
{
    inline std::vector<size_t> updateEnergyOrder(std::span<uint64_t const> energyIds, std::vector<uint64_t>& energyOrder)
    {
        std::vector<size_t> result;
        std::unordered_map<uint64_t, size_t> indices;
        indices.reserve(energyIds.size());
        for (size_t i = 0; i < energyIds.size(); ++i)
        {
            if (!indices.emplace(energyIds[i], i).second)
            {
                throw std::logic_error("Duplicate Metal geometry energy ID");
            }
        }
        std::vector<uint64_t> updatedOrder;
        updatedOrder.reserve(energyIds.size());
        result.reserve(energyIds.size());
        for (auto id : energyOrder)
        {
            if (auto found = indices.find(id); found != indices.end())
            {
                updatedOrder.push_back(id);
                result.push_back(found->second);
                indices.erase(found);
            }
        }
        for (size_t i = 0; i < energyIds.size(); ++i)
        {
            if (indices.contains(energyIds[i]))
            {
                updatedOrder.push_back(energyIds[i]);
                result.push_back(i);
            }
        }
        energyOrder = std::move(updatedOrder);
        return result;
    }
}
