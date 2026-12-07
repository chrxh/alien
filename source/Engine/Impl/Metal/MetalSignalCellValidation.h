#pragma once

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

#include "MetalTypes.h"

namespace AlienMetal
{
    inline void validateSignalCells(std::span<SignalCellData const> cells, std::span<SignalEntryData const> entries)
    {
        std::vector<UInt> starts;
        for (auto const& cell : cells)
        {
            if (cell.type >= SIGNAL_CELL_TYPE_COUNT || (cell.flags & ~(SIGNAL_ADDITIVE | SIGNAL_READ_ONLY | COMMUNICATOR_ONEWAY)) != 0 || cell.channelMask > 65535
                || !std::isfinite(cell.minimum) || !std::isfinite(cell.maximum) || !std::isfinite(cell.newSignalWeight)
                || cell.newSignalWeight < 0 || cell.newSignalWeight > 1)
            {
                throw std::invalid_argument("Invalid Metal signal-cell settings");
            }
            if (cell.type == SIGNAL_DEPOT_CELL && (!std::isfinite(cell.depotLimit) || cell.depotLimit < 0
                || !std::isfinite(cell.depotStored) || cell.depotStored < 0))
            {
                throw std::invalid_argument("Invalid Metal depot storage");
            }
            if (cell.type == SIGNAL_COMMUNICATOR_CELL && (cell.mode > COMMUNICATOR_RECEIVER || cell.senderRange > 255
                || cell.receiverColors > 65535 || cell.lineageRestriction > 2))
            {
                throw std::invalid_argument("Invalid Metal communicator settings");
            }
            if (cell.type == SIGNAL_GENERATOR_CELL && cell.mode > GENERATOR_SAWTOOTH)
            {
                throw std::invalid_argument("Invalid Metal generator mode");
            }
            if ((cell.type == SIGNAL_ATTACKER_CELL && (cell.mode > ATTACK_CREATURE || cell.attackColors > 65535))
                || (cell.type == SIGNAL_DEFENDER_CELL && cell.mode > DEFEND_AGAINST_INJECTOR))
            {
                throw std::invalid_argument("Invalid Metal attacker or defender settings");
            }
            if (cell.type == SIGNAL_INJECTOR_CELL && cell.injectorGeneIndex > 65535)
            {
                throw std::invalid_argument("Invalid Metal injector gene index");
            }
            if (cell.type == SIGNAL_DETONATOR_CELL && cell.detonatorState > DETONATOR_EXPLODED)
            {
                throw std::invalid_argument("Invalid Metal detonator state");
            }
            if (cell.type == SIGNAL_RECONNECTOR_CELL
                && (cell.mode > RECONNECT_CREATURE || cell.reconnectorColors > 65535 || cell.lineageRestriction > 2))
            {
                throw std::invalid_argument("Invalid Metal reconnector mode or restrictions");
            }
            if (cell.type == SIGNAL_MEMORY_CELL)
            {
                if (cell.mode > MEMORY_INTEGRATOR || cell.entryCount > MEMORY_ENTRY_LIMIT || cell.delay > MEMORY_ENTRY_LIMIT
                    || cell.initialized > 255 || cell.ringIndex > 255 || cell.recorderState > 2 || cell.written > 255 || cell.read > 255
                    || std::uint64_t(cell.entryStart) + MEMORY_ENTRY_LIMIT > entries.size()
                    || (cell.mode == MEMORY_DELAY && cell.delay != 0 && cell.entryCount == cell.delay && cell.ringIndex >= cell.entryCount))
                {
                    throw std::invalid_argument("Invalid Metal memory-cell storage or process state");
                }
                starts.push_back(cell.entryStart);
            }
        }
        std::ranges::sort(starts);
        for (std::size_t i = 1; i < starts.size(); ++i)
        {
            if (starts.at(i) - starts.at(i - 1) < MEMORY_ENTRY_LIMIT)
            {
                throw std::invalid_argument("Metal memory-cell storage regions overlap");
            }
        }
        for (auto const& entry : entries)
        {
            if (std::ranges::any_of(entry.channels, [](float value) { return !std::isfinite(value); }))
            {
                throw std::invalid_argument("Invalid Metal stored signal");
            }
        }
    }
}
