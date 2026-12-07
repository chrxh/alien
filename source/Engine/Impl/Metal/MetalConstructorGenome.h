#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <Data/GenomeDesc.h>

#include "MetalTypes.h"

namespace AlienMetal
{
    inline void appendConstructorGenome(
        GenomeDesc const& genome, std::vector<ConstructorGeneData>& genes, std::vector<ConstructorNodeData>& nodes)
    {
        if (genome._genes.size() >= INVALID_INDEX || genes.size() >= INVALID_INDEX - genome._genes.size())
        {
            throw std::length_error("Too many Metal constructor genes");
        }
        auto first = genes.size();
        for (auto const& gene : genome._genes)
        {
            if (gene._nodes.size() >= INVALID_INDEX || nodes.size() >= INVALID_INDEX - gene._nodes.size())
            {
                throw std::length_error("Too many Metal constructor nodes");
            }
            genes.push_back({UInt(nodes.size()), UInt(gene._nodes.size()), 0, 0});
            for (auto const& node : gene._nodes)
            {
                ConstructorNodeData data{};
                if (node._constructor)
                {
                    auto const& constructor = *node._constructor;
                    data = {1, std::uint16_t(constructor._geneIndex), std::uint8_t(constructor._numBranches), UInt(constructor._numConcatenations),
                        UInt(constructor._provideEnergy), constructor._separation ? 1u : 0u};
                    if (data.provideEnergy > 1)
                    {
                        throw std::invalid_argument("Invalid Metal genome constructor energy mode");
                    }
                }
                nodes.push_back(data);
            }
        }
        if (genome._genes.empty())
        {
            return;
        }
        struct Frame
        {
            UInt gene;
            UInt nextNode;
        };
        std::vector<UInt> state(genome._genes.size());
        std::vector<Frame> stack{{0, 0}};
        state.at(0) = 1;
        while (!stack.empty())
        {
            auto& frame = stack.back();
            auto& gene = genes.at(first + frame.gene);
            if (frame.nextNode < gene.nodeCount)
            {
                auto const& node = nodes.at(gene.nodeStart + frame.nextNode++);
                auto reached = node.geneIndex;
                if (node.available != 0 && reached != 0 && reached < state.size() && state.at(reached) == 0)
                {
                    state.at(reached) = 1;
                    stack.push_back({reached, 0});
                }
                continue;
            }
            std::uint64_t count = 0;
            for (UInt i = 0; i < gene.nodeCount; ++i)
            {
                ++count;
                auto const& node = nodes.at(gene.nodeStart + i);
                if (node.available == 0 || node.geneIndex == 0 || node.geneIndex >= state.size())
                {
                    continue;
                }
                auto const& reached = genes.at(first + node.geneIndex);
                auto cells = std::uint64_t(node.provideEnergy == 1 ? reached.transitiveCells : reached.nodeCount);
                auto branches = node.separation != 0 ? 1u : node.numBranches;
                auto concatenations = node.numConcatenations == 0x7fffffffu ? 1u : UInt(std::max(1, std::bit_cast<int>(node.numConcatenations)));
                count += std::min<std::uint64_t>(cells * branches * concatenations, 1000000);
            }
            gene.transitiveCells = UInt(std::min<std::uint64_t>(count, 1000000));
            state.at(frame.gene) = 2;
            stack.pop_back();
        }
    }
}
