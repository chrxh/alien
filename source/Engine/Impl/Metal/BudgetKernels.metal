#include "MetalBudgetMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(BudgetParameters) == 48, "Budget parameters must match the host");
static_assert(sizeof(BudgetState) == 16, "Budget state must match the host");

kernel void gatherRadiationBudgetEvents(
    device const uint* flags [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device uint* indices [[buffer(2)]],
    constant Parameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount && flags[index] != 0)
    {
        indices[offsets[index]] = index;
    }
}

kernel void applyRadiationBackflow(
    device uint* flags [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device const uint* indices [[buffer(2)]],
    device EnergyParticle* proposals [[buffer(3)]],
    device BudgetState& state [[buffer(4)]],
    constant BudgetParameters& parameters [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index != 0 || parameters.objectCount == 0)
    {
        return;
    }
    auto last = parameters.objectCount - 1;
    auto count = offsets[last] + flags[last];
    auto pool = state.energy;
    state.initialEnergy = pool;
    auto limit = budgetFromFloat(parameters.backflowLimit);
    for (uint event = 0; event < count; ++event)
    {
        auto object = indices[event];
        auto proposal = proposals[object];
        auto factor = parameters.backflowFactor[proposal.color];
        if (factor > 0.0f)
        {
            auto credit = budgetFromFloat(proposal.energy * factor);
            auto credited = budgetAdd(pool, credit);
            if (credited <= limit)
            {
                pool = credited;
                proposal.energy *= 1.0f - factor;
                proposals[object] = proposal;
            }
            else
            {
                pool = budgetSubtract(credited, credit);
            }
        }
        flags[object] = proposal.energy > 1.0e-4f ? 1u : 0u;
    }
    state.energy = pool;
}

kernel void rollbackRadiationBudget(
    device BudgetState& state [[buffer(0)]],
    device const uint* result [[buffer(1)]],
    constant Parameters& parameters [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index == 0 && result[1] != 0 && parameters.particleCount != 0)
    {
        state.energy = state.initialEnergy;
    }
}
