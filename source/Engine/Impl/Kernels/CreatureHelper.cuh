#pragma once

#include "Entities.cuh"

class CreatureHelper
{
public:
    // Must be called whenever the genome of the creature is replaced or changed
    __inline__ __device__ static void updateGenomeColorBitset(Creature* creature);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/
__inline__ __device__ void CreatureHelper::updateGenomeColorBitset(Creature* creature)
{
    auto colorBitset = 0u;
    auto const& genome = *creature->genome;
    for (int i = 0; i < genome.numGenes; ++i) {
        auto const& gene = genome.genes[i];
        for (int j = 0; j < gene.numNodes; ++j) {
            colorBitset |= 1u << gene.nodes[j].color;
        }
    }
    creature->genomeColorBitset = colorBitset;
}
