#include "MetalMath.h"

static_assert(sizeof(DetonatorParameters) == 328 && sizeof(DetonatorAction) == 8, "Detonator layouts must match the host");

kernel void collectDetonators(
    device const ParticleProperties* properties [[buffer(0)]],
    device const CellStateData* cells [[buffer(1)]],
    device const SignalCellData* signals [[buffer(2)]],
    device const NeuralStateData* neural [[buffer(3)]],
    device DetonatorAction* actions [[buffer(4)]],
    constant DetonatorParameters& arguments [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount)
    {
        return;
    }
    actions[index] = {0u, 0u};
    if (properties[index].type != CELL_PARTICLE || signals[index].type != SIGNAL_DETONATOR_CELL)
    {
        return;
    }
    auto state = signals[index].detonatorState;
    auto activeShock = state == DETONATOR_EXPLODED && neural[index].eventCounter > 0;
    actions[index].action = state == DETONATOR_ACTIVATED || activeShock
        || (state == DETONATOR_READY && signalCellReady(index, properties, cells)) ? 1u : 0u;
}

inline DetonatorAction updateDetonator(
    uint index,
    device SignalCellData* signals,
    device NeuralStateData* neural,
    device RandomState* randomStates)
{
    auto stateAddress = reinterpret_cast<device atomic_uint*>(&signals[index].detonatorState);
    auto countdownAddress = reinterpret_cast<device atomic_uint*>(&signals[index].detonatorCountdown);
    auto state = atomic_load_explicit(stateAddress, memory_order_relaxed);
    if (state == DETONATOR_EXPLODED)
    {
        auto counter = neural[index].eventCounter;
        if (neural[index].event == CELL_EVENT_DETONATION && counter < DETONATOR_EVENT_DURATION
            && counter >= DETONATOR_EVENT_DURATION - DETONATOR_SHOCK_DURATION)
        {
            return {2u, 0u};
        }
        return {0u, 0u};
    }
    if (state == DETONATOR_READY && abs(neural[index].activity.signals[0]) >= 0.1f)
    {
        atomic_store_explicit(stateAddress, uint(DETONATOR_ACTIVATED), memory_order_relaxed);
        state = DETONATOR_ACTIVATED;
    }
    if (state != DETONATOR_ACTIVATED)
    {
        return {0u, 0u};
    }
    auto countdown = as_type<int>(atomic_load_explicit(countdownAddress, memory_order_relaxed));
    if (countdown >= 0)
    {
        countdown = as_type<int>(atomic_fetch_sub_explicit(countdownAddress, 1u, memory_order_relaxed)) - 1;
    }
    if (countdown == -1)
    {
        neural[index].event = CELL_EVENT_DETONATION;
        neural[index].eventCounter = DETONATOR_EVENT_DURATION;
        atomic_store_explicit(countdownAddress, 0u, memory_order_relaxed);
        atomic_store_explicit(stateAddress, uint(DETONATOR_EXPLODED), memory_order_relaxed);
        auto random = randomStates[index];
        auto seed = nextRandom(random);
        randomStates[index] = random;
        return {1u, seed};
    }
    return {0u, 0u};
}

struct DetonatorContext
{
    device Particle* particles;
    device const ParticleProperties* properties;
    device SignalCellData* signals;
    device const NeuralStateData* neural;
    device const atomic_uint* heads;
    device const GridEntry* entries;
    constant DetonatorParameters* arguments;
};

inline void applyDetonatorTarget(thread const DetonatorContext& context, uint index, uint other, DetonatorAction action, ulong visit)
{
    constant auto& physics = context.arguments->physics;
    auto sourcePosition = context.particles[index].position;
    auto targetPosition = context.particles[other].position;
    if ((context.particles[other].flags & STATIC_PARTICLE) != 0
        || ((context.particles[index].flags ^ context.particles[other].flags) & DETACHED_PARTICLE) != 0)
    {
        return;
    }
    auto radius = context.arguments->radius[context.properties[index].color];
    auto delta = wrapDirection(targetPosition - sourcePosition, physics.worldSize);
    auto velocity = reinterpret_cast<device float*>(&context.particles[other].velocity);
    if (action.action == 1u)
    {
        if (other == index || precise::length(targetPosition - sourcePosition) > radius)
        {
            return;
        }
        auto lengthSquared = dot(delta, delta);
        if (lengthSquared > 1.0e-4f)
        {
            auto force = delta / lengthSquared * radius * 2.0f;
            attackerAddEnergy(velocity, force.x);
            attackerAddEnergy(velocity + 1, force.y);
        }
        if (context.properties[other].type == CELL_PARTICLE && context.signals[other].type == SIGNAL_DETONATOR_CELL)
        {
            auto state = reinterpret_cast<device atomic_uint*>(&context.signals[other].detonatorState);
            if (atomic_load_explicit(state, memory_order_relaxed) != DETONATOR_EXPLODED)
            {
                auto random = makeRandom(ulong(action.seed), (ulong(other) << 32u) ^ visit);
                auto draw = float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f;
                if (draw < context.arguments->chainProbability[context.properties[index].color])
                {
                    atomic_store_explicit(state, uint(DETONATOR_ACTIVATED), memory_order_relaxed);
                    atomic_store_explicit(reinterpret_cast<device atomic_uint*>(&context.signals[other].detonatorCountdown), 1u, memory_order_relaxed);
                }
            }
        }
    }
    else
    {
        auto step = DETONATOR_EVENT_DURATION - context.neural[index].eventCounter;
        auto inner = radius * (1.0f + 7.0f * float(step - 1u) / float(DETONATOR_SHOCK_DURATION));
        auto outer = radius * (1.0f + 7.0f * float(step) / float(DETONATOR_SHOCK_DURATION));
        auto distance = precise::length(delta);
        if (!(distance > inner && distance <= outer))
        {
            return;
        }
        auto direction = delta / distance;
        auto flow = 1.2f * sqrt(radius / distance);
        auto radial = dot(float2(attackerReadEnergy(velocity), attackerReadEnergy(velocity + 1)), direction);
        if (radial < flow)
        {
            auto change = direction * (flow - radial);
            attackerAddEnergy(velocity, change.x);
            attackerAddEnergy(velocity + 1, change.y);
        }
    }
}

inline void visitDetonatorGridCell(thread const DetonatorContext& context, uint index, int2 position, DetonatorAction action, ulong visit)
{
    constant auto& physics = context.arguments->physics;
    auto cell = wrapCell(position.x, physics.gridWidth) + wrapCell(position.y, physics.gridHeight) * physics.gridWidth;
    auto entry = atomic_load_explicit(&context.heads[cell], memory_order_relaxed);
    for (uint level = 0; level < 10u && entry != INVALID_INDEX; ++level)
    {
        auto record = context.entries[entry];
        applyDetonatorTarget(context, index, record.particleIndex, action, visit * 10ul + ulong(level));
        entry = record.next;
    }
}

kernel void applyDetonatorEffects(
    device Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device SignalCellData* signals [[buffer(2)]],
    device NeuralStateData* neural [[buffer(3)]],
    device const atomic_uint* heads [[buffer(4)]],
    device const GridEntry* entries [[buffer(5)]],
    device const DetonatorAction* actions [[buffer(6)]],
    device RandomState* randomStates [[buffer(7)]],
    constant DetonatorParameters& arguments [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    auto index = group.x;
    if (index >= arguments.physics.particleCount || actions[index].action == 0)
    {
        return;
    }
    threadgroup DetonatorAction action;
    if (lane == 0)
    {
        action = updateDetonator(index, signals, neural, randomStates);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (action.action == 0)
    {
        return;
    }
    DetonatorContext context{particles, properties, signals, neural, heads, entries, &arguments};
    auto origin = int2(floor(particles[index].position));
    auto radius = arguments.radius[properties[index].color];
    if (action.action == 1u)
    {
        auto range = int(ceil(radius));
        auto width = ulong(2 * range + 1);
        for (ulong scan = ulong(lane); scan < width * width; scan += ulong(DETONATOR_THREAD_COUNT))
        {
            int2 position{origin.x - range + int(scan % width), origin.y - range + int(scan / width)};
            visitDetonatorGridCell(context, index, position, action, scan);
        }
    }
    else
    {
        auto step = DETONATOR_EVENT_DURATION - neural[index].eventCounter;
        auto inner = radius * (1.0f + 7.0f * float(step - 1u) / float(DETONATOR_SHOCK_DURATION));
        auto outer = radius * (1.0f + 7.0f * float(step) / float(DETONATOR_SHOCK_DURATION));
        auto range = int(ceil(outer)) + 1;
        for (int y = -range + int(lane); y <= range; y += int(DETONATOR_THREAD_COUNT))
        {
            auto nearY = float(max(abs(y) - 1, 0));
            auto farY = float(abs(y) + 1);
            auto outerX = int(ceil(sqrt(max(outer * outer - nearY * nearY, 0.0f)))) + 1;
            auto innerX = farY < inner ? int(floor(sqrt(inner * inner - farY * farY))) - 1 : -1;
            for (int x = -outerX; x <= outerX; ++x)
            {
                if (abs(x) <= innerX)
                {
                    x = innerX;
                    continue;
                }
                visitDetonatorGridCell(context, index, origin + int2(x, y), action, 0ul);
            }
        }
    }
}
