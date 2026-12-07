#pragma once

#include <cmath>

#include "MetalTypes.h"

namespace AlienMetal
{
    inline bool isValidCreatureState(CreatureStateData const& creature)
    {
        return std::isfinite(creature.frontAngle) && creature.hostConfirmed <= 1 && creature.active <= 1
            && creature.mutationState < BIOLOGY_MUTATION_STATE_COUNT && creature.resistanceToInjection <= 1
            && std::isfinite(creature.accumulatedMutations) && creature.accumulatedMutations >= 0
            && std::isfinite(creature.accumulatedMutationsInLineage) && creature.accumulatedMutationsInLineage >= 0
            && creature.constructorInflowLock == 0;
    }

    inline bool isValidCellState(CellStateData const& cell)
    {
        return cell.state < BIOLOGY_STATE_COUNT && cell.lastUpdate <= 255 && cell.nodeIndex <= 65535 && cell.geneIndex <= 65535 && cell.branchIndex <= 255
            && cell.constructorGeneIndex <= 65535 && cell.constructorCurrentOffspring <= 65535 && std::isfinite(cell.frontAngle)
            && std::isfinite(cell.rawEnergyConductivity) && cell.rawEnergyConductivity >= 0 && cell.rawEnergyConductivity <= 1
            && std::isfinite(cell.constructorReservedEnergy) && cell.constructorReservedEnergy >= 0
            && std::isfinite(cell.constructorAngle) && cell.constructorProvideEnergy <= 2 && cell.constructorSeparation <= 1
            && cell.constructorReady <= 1 && cell.constructorEnergyNeeded <= 1
            && cell.constructorNumBranches <= 255
            && (cell.constructorOffspringIndex == INVALID_INDEX || (cell.flags & BIOLOGY_CONSTRUCTOR) != 0)
            && (cell.flags & ~(BIOLOGY_HEAD_CELL | BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE)) == 0
            && ((cell.flags & BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE) == 0 || (cell.flags & BIOLOGY_CONSTRUCTOR) != 0);
    }
}
