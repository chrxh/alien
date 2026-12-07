#include "MetalMath.h"

static_assert(sizeof(SensorDensitySlot) == 48 && alignof(SensorDensitySlot) == 4, "Sensor density layouts must match the host");
static_assert(sizeof(SensorGridParameters) == 256, "Sensor grid parameters must match the host");

constant uint SENSOR_DENSITY_SLOT_SIZE = 8;
constant uint SENSOR_SOLID_TILE_SIZE = 8;
constant uint SENSOR_SOLID_BLOCK_SIZE = 32;
constant uint SENSOR_SOLID_MAX_AREA_SIZE = 17;

inline uint2 sensorDensityDimensions(constant SensorGridParameters& parameters)
{
    return uint2(parameters.physics.gridWidth, parameters.physics.gridHeight) / SENSOR_DENSITY_SLOT_SIZE;
}

inline uint2 sensorSolidTileDimensions(constant SensorGridParameters& parameters)
{
    return (uint2(parameters.physics.gridWidth, parameters.physics.gridHeight) + SENSOR_SOLID_MAX_AREA_SIZE + SENSOR_SOLID_TILE_SIZE - 1)
        / SENSOR_SOLID_TILE_SIZE;
}

inline uint2 sensorSolidBlockDimensions(constant SensorGridParameters& parameters)
{
    return (uint2(parameters.physics.gridWidth, parameters.physics.gridHeight) + SENSOR_SOLID_BLOCK_SIZE - 1) / SENSOR_SOLID_BLOCK_SIZE;
}

inline int sensorDensityIndex(float2 position, constant SensorGridParameters& parameters)
{
    auto dimensions = int2(sensorDensityDimensions(parameters));
    auto slot = int2(position) / int(SENSOR_DENSITY_SLOT_SIZE);
    auto index = slot.x + slot.y * dimensions.x;
    return index >= 0 && index < dimensions.x * dimensions.y ? index : -1;
}

inline float sensorEnergyDensity(device const SensorDensitySlot* densities, float2 position, constant SensorGridParameters& parameters)
{
    auto index = sensorDensityIndex(position, parameters);
    return index < 0 ? 0.0f : as_type<float>(atomic_load_explicit(&densities[index].energyBits, memory_order_relaxed)) / 64.0f;
}

inline float sensorFreeCellDensity(
    device const SensorDensitySlot* densities, float2 position, uint restrictToColors, constant SensorGridParameters& parameters)
{
    auto index = sensorDensityIndex(position, parameters);
    if (index < 0)
    {
        return 0.0f;
    }
    // CUDA adds into packed bytes. Reconstruct the sums before extracting bytes so overflow carries to the following color and total.
    ulong first = 0;
    ulong second = ulong(atomic_load_explicit(&densities[index].totalFreeCells, memory_order_relaxed)) << 16;
    for (uint color = 0; color < COLOR_COUNT; ++color)
    {
        auto count = ulong(atomic_load_explicit(&densities[index].freeCellCounts[color], memory_order_relaxed));
        if (color < 8)
        {
            first += count << (color * 8);
        }
        else
        {
            second += count << ((color - 8) * 8);
        }
    }
    if (restrictToColors == 0x3ff)
    {
        return float((second >> 16) & 0xff) / 64.0f;
    }
    uint matched = 0;
    for (uint color = 0; color < COLOR_COUNT; ++color)
    {
        if (((restrictToColors >> color) & 1) != 0)
        {
            matched += uint(((color < 8 ? first : second) >> ((color < 8 ? color : color - 8) * 8)) & 0xff);
        }
    }
    return float(matched) / 64.0f;
}

inline void sensorSetSolidBit(device atomic_uint* tiles, uint2 position, constant SensorGridParameters& parameters)
{
    auto dimensions = sensorSolidTileDimensions(parameters);
    auto tile = position / SENSOR_SOLID_TILE_SIZE;
    auto bit = (position.y % SENSOR_SOLID_TILE_SIZE) * SENSOR_SOLID_TILE_SIZE + position.x % SENSOR_SOLID_TILE_SIZE;
    auto word = (tile.x + tile.y * dimensions.x) * 2 + bit / 32;
    atomic_fetch_or_explicit(&tiles[word], 1u << (bit % 32), memory_order_relaxed);
}

inline bool sensorHasSolid(device const atomic_uint* tiles, int2 position, constant SensorGridParameters& parameters)
{
    uint2 wrapped{wrapCell(position.x, parameters.physics.gridWidth), wrapCell(position.y, parameters.physics.gridHeight)};
    auto dimensions = sensorSolidTileDimensions(parameters);
    auto tile = wrapped / SENSOR_SOLID_TILE_SIZE;
    auto bit = (wrapped.y % SENSOR_SOLID_TILE_SIZE) * SENSOR_SOLID_TILE_SIZE + wrapped.x % SENSOR_SOLID_TILE_SIZE;
    auto word = (tile.x + tile.y * dimensions.x) * 2 + bit / 32;
    return (atomic_load_explicit(&tiles[word], memory_order_relaxed) & (1u << (bit % 32))) != 0;
}

inline bool sensorHasSolidNearBlockOf(device const atomic_uint* blocks, float2 position, constant SensorGridParameters& parameters)
{
    auto block = uint2(floor(position)) / SENSOR_SOLID_BLOCK_SIZE;
    auto dimensions = sensorSolidBlockDimensions(parameters);
    if (block.x >= dimensions.x - 1 || block.y >= dimensions.y - 1)
    {
        return true;
    }
    return atomic_load_explicit(&blocks[block.x + block.y * dimensions.x], memory_order_relaxed) != 0;
}

inline bool sensorHasSolidInArea(
    device const atomic_uint* tiles, int2 minimum, int2 maximum, constant SensorGridParameters& parameters)
{
    int2 world{int(parameters.physics.gridWidth), int(parameters.physics.gridHeight)};
    for (uint axis = 0; axis < 2; ++axis)
    {
        if (maximum[axis] - minimum[axis] >= world[axis])
        {
            minimum[axis] = 0;
            maximum[axis] = world[axis] - 1;
        }
    }
    int2 start{int(wrapCell(minimum.x, uint(world.x))), int(wrapCell(minimum.y, uint(world.y)))};
    auto end = start + maximum - minimum;
    auto dimensions = sensorSolidTileDimensions(parameters);
    auto firstTile = start / int(SENSOR_SOLID_TILE_SIZE);
    auto lastTile = end / int(SENSOR_SOLID_TILE_SIZE);
    for (int y = firstTile.y; y <= lastTile.y; ++y)
    {
        for (int x = firstTile.x; x <= lastTile.x; ++x)
        {
            auto firstRow = max(start.y - y * 8, 0);
            auto lastRow = min(end.y - y * 8, 7);
            auto rows = lastRow - firstRow + 1;
            auto rowsMask = (~0ull >> (64 - 8 * rows)) << (8 * firstRow);
            auto firstColumn = max(start.x - x * 8, 0);
            auto lastColumn = min(end.x - x * 8, 7);
            auto columnsInRow = (0xffull >> (7 - lastColumn + firstColumn)) << firstColumn;
            auto mask = rowsMask & (columnsInRow * 0x0101010101010101ull);
            auto word = (uint(x) + uint(y) * dimensions.x) * 2;
            auto bits = ulong(atomic_load_explicit(&tiles[word], memory_order_relaxed))
                | (ulong(atomic_load_explicit(&tiles[word + 1], memory_order_relaxed)) << 32);
            if ((bits & mask) != 0)
            {
                return true;
            }
        }
    }
    return false;
}

kernel void resetSensorGrid(
    device SensorDensitySlot* densities [[buffer(0)]],
    device atomic_uint* tiles [[buffer(1)]],
    device atomic_uint* blocks [[buffer(2)]],
    constant SensorGridParameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    auto densityDimensions = sensorDensityDimensions(parameters);
    if (index < densityDimensions.x * densityDimensions.y)
    {
        atomic_store_explicit(&densities[index].energyBits, 0u, memory_order_relaxed);
        atomic_store_explicit(&densities[index].totalFreeCells, 0u, memory_order_relaxed);
        for (uint color = 0; color < COLOR_COUNT; ++color)
        {
            atomic_store_explicit(&densities[index].freeCellCounts[color], 0u, memory_order_relaxed);
        }
    }
    auto tileDimensions = sensorSolidTileDimensions(parameters);
    if (index < tileDimensions.x * tileDimensions.y * 2)
    {
        atomic_store_explicit(&tiles[index], 0u, memory_order_relaxed);
    }
    auto blockDimensions = sensorSolidBlockDimensions(parameters);
    if (index < blockDimensions.x * blockDimensions.y)
    {
        atomic_store_explicit(&blocks[index], 0u, memory_order_relaxed);
    }
}

kernel void fillSensorSolidGrid(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device atomic_uint* tiles [[buffer(2)]],
    device atomic_uint* blocks [[buffer(3)]],
    constant SensorGridParameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.physics.particleCount || properties[index].type != SOLID_PARTICLE)
    {
        return;
    }
    auto position = uint2(floor(wrapPosition(particles[index].position, parameters.physics.worldSize)));
    auto dimensions = sensorSolidBlockDimensions(parameters);
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            uint2 neighbor{wrapCell(int(position.x) + dx, parameters.physics.gridWidth), wrapCell(int(position.y) + dy, parameters.physics.gridHeight)};
            auto block = neighbor / SENSOR_SOLID_BLOCK_SIZE;
            atomic_store_explicit(&blocks[block.x + block.y * dimensions.x], 1u, memory_order_relaxed);
        }
    }
    sensorSetSolidBit(tiles, position, parameters);
    if (position.x < SENSOR_SOLID_MAX_AREA_SIZE)
    {
        sensorSetSolidBit(tiles, position + uint2(parameters.physics.gridWidth, 0), parameters);
    }
    if (position.y < SENSOR_SOLID_MAX_AREA_SIZE)
    {
        sensorSetSolidBit(tiles, position + uint2(0, parameters.physics.gridHeight), parameters);
    }
    if (position.x < SENSOR_SOLID_MAX_AREA_SIZE && position.y < SENSOR_SOLID_MAX_AREA_SIZE)
    {
        sensorSetSolidBit(tiles, position + uint2(parameters.physics.gridWidth, parameters.physics.gridHeight), parameters);
    }
}

kernel void fillSensorFreeCellDensity(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device SensorDensitySlot* densities [[buffer(2)]],
    constant SensorGridParameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.physics.particleCount || properties[index].type != FREE_CELL_PARTICLE)
    {
        return;
    }
    auto slot = sensorDensityIndex(particles[index].position, parameters);
    if (slot >= 0)
    {
        auto color = properties[index].color % COLOR_COUNT;
        atomic_fetch_add_explicit(&densities[slot].freeCellCounts[color], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&densities[slot].totalFreeCells, 1u, memory_order_relaxed);
    }
}

kernel void fillSensorEnergyDensity(
    device const EnergyParticle* particles [[buffer(0)]],
    device SensorDensitySlot* densities [[buffer(1)]],
    constant SensorGridParameters& parameters [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.energyCount)
    {
        return;
    }
    auto slot = sensorDensityIndex(particles[index].position, parameters);
    if (slot >= 0)
    {
        auto expected = atomic_load_explicit(&densities[slot].energyBits, memory_order_relaxed);
        while (!atomic_compare_exchange_weak_explicit(&densities[slot].energyBits, &expected,
            as_type<uint>(as_type<float>(expected) + particles[index].energy), memory_order_relaxed, memory_order_relaxed))
        {
        }
    }
}

kernel void fillSensorRadiationDensity(
    device const EnergyParticle* particles [[buffer(0)]],
    device const uint* radiationResult [[buffer(1)]],
    device SensorDensitySlot* densities [[buffer(2)]],
    constant SensorGridParameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= radiationResult[0])
    {
        return;
    }
    auto slot = sensorDensityIndex(particles[index].position, parameters);
    if (slot >= 0)
    {
        auto expected = atomic_load_explicit(&densities[slot].energyBits, memory_order_relaxed);
        while (!atomic_compare_exchange_weak_explicit(&densities[slot].energyBits, &expected,
            as_type<uint>(as_type<float>(expected) + particles[index].energy), memory_order_relaxed, memory_order_relaxed))
        {
        }
    }
}

kernel void resetSensorObjectLinks(
    device atomic_uint* links [[buffer(0)]],
    constant SensorGridParameters& parameters [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.physics.particleCount)
    {
        atomic_store_explicit(&links[index], uint(INVALID_INDEX), memory_order_relaxed);
    }
}

kernel void fillSensorObjectGrid(
    device const Particle* particles [[buffer(0)]],
    device atomic_uint* heads [[buffer(1)]],
    device atomic_uint* links [[buffer(2)]],
    constant SensorGridParameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.physics.particleCount)
    {
        return;
    }
    auto position = uint2(floor(wrapPosition(particles[index].position, parameters.physics.worldSize)));
    auto slot = position.x + position.y * parameters.physics.gridWidth;
    uint previous = INVALID_INDEX;
    while (!atomic_compare_exchange_weak_explicit(&heads[slot], &previous, index, memory_order_relaxed, memory_order_relaxed) && previous == INVALID_INDEX)
    {
    }
    for (uint level = 0; level < 10 && previous != INVALID_INDEX; ++level)
    {
        uint next = INVALID_INDEX;
        while (!atomic_compare_exchange_weak_explicit(&links[previous], &next, index, memory_order_relaxed, memory_order_relaxed) && next == INVALID_INDEX)
        {
        }
        previous = next;
    }
}
