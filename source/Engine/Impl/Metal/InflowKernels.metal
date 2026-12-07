#include "MetalMath.h"
#include "MetalBudgetMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(InflowParameters) == 312 && sizeof(InflowTask) == 24, "Inflow layouts must match the host");

kernel void grantSourceInflow(
    device const RadiationSource* sources [[buffer(0)]],
    device const uint* active [[buffer(1)]],
    device BudgetState& state [[buffer(2)]],
    device InflowTask* tasks [[buffer(3)]],
    device uint* result [[buffer(4)]],
    device const uint* radiation [[buffer(5)]],
    device const uint* splits [[buffer(6)]],
    constant InflowParameters& arguments [[buffer(7)]],
    uint index [[thread_position_in_grid]])
{
    if (index != 0)
    {
        return;
    }
    auto pool = state.energy;
    uint total = 0;
    float totalInflow = 0.0f;
    for (uint color = 0; color < COLOR_COUNT; ++color)
    {
        totalInflow += arguments.rates[color];
    }
    for (uint source = 0; source < arguments.sourceCount; ++source)
    {
        for (uint color = 0; color < COLOR_COUNT; ++color)
        {
            InflowTask task{source, color, 0u, total, 0.0f, 0u};
            auto requested = arguments.rates[color] * sources[source].relativeStrength;
            if (totalInflow >= 1.0e-4f && active[source] != 0 && requested >= 1.0e-4f)
            {
                float granted;
                auto amount = budgetFromFloat(requested);
                if (pool == budgetFromFloatBits(0x7f7fffffu))
                {
                    granted = requested;
                }
                else if (pool >= amount)
                {
                    granted = requested;
                    pool = budgetSubtract(pool, amount);
                }
                else
                {
                    granted = budgetToFloat(pool);
                    pool = 0;
                }
                if (granted >= 1.0e-4f)
                {
                    auto count = max(1, int(min(1000.0f, granted / 10.0f)));
                    task.count = uint(count);
                    task.energy = granted / float(count);
                    total += task.count;
                }
            }
            tasks[source * COLOR_COUNT + color] = task;
        }
    }
    auto preceding = ulong(radiation[0]) + ulong(splits[0]);
    auto invalidStart = arguments.nextId == 0 || preceding > ~ulong(0) - arguments.nextId;
    auto firstId = invalidStart ? 0ul : arguments.nextId + preceding;
    auto exhausted = total != 0 && (firstId == 0 || ulong(total - 1) > ~ulong(0) - firstId);
    result[0] = exhausted ? 0u : total;
    result[1] = exhausted ? 1u : 0u;
    if (!exhausted)
    {
        state.energy = pool;
    }
}

kernel void emitSourceInflow(
    device const RadiationSource* sources [[buffer(0)]],
    device const InflowTask* tasks [[buffer(1)]],
    device const uint* result [[buffer(2)]],
    device const uint* radiation [[buffer(3)]],
    device const uint* splits [[buffer(4)]],
    device const uint* originalCount [[buffer(5)]],
    device EnergyParticle* output [[buffer(6)]],
    device EnergyMetadata* metadata [[buffer(7)]],
    device RandomState* randomStates [[buffer(8)]],
    device uint* finalCount [[buffer(9)]],
    constant InflowParameters& arguments [[buffer(10)]],
    uint index [[thread_position_in_grid]])
{
    auto count = result[0];
    auto base = *originalCount;
    if (index == 0)
    {
        *finalCount = base + count;
    }
    if (index >= count)
    {
        return;
    }
    uint lower = 0;
    auto upper = arguments.taskCount;
    while (lower < upper)
    {
        auto middle = lower + (upper - lower) / 2;
        auto task = tasks[middle];
        if (task.offset + task.count <= index)
        {
            lower = middle + 1;
        }
        else
        {
            upper = middle;
        }
    }
    auto task = tasks[lower];
    auto id = arguments.nextId + ulong(radiation[0]) + ulong(splits[0]) + ulong(index);
    auto random = makeRandom(arguments.randomSeed ^ id ^ 0xd1b54a32d192ed03ull, id);
    float2 position;
    float2 velocity;
    sampleRadiationSource(sources[task.source], position, velocity, random);
    auto destination = base + index;
    output[destination] = {wrapPosition(position, arguments.physics.worldSize), velocity, task.energy, task.color};
    metadata[destination] = {id, INVALID_INDEX, 1u};
    randomStates[destination] = makeRandom(arguments.randomSeed ^ id, id);
}
