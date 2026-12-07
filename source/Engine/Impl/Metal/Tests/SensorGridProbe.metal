struct SensorGridQuery
{
    float2 position;
    int2 minimum;
    int2 maximum;
    uint colors;
    uint padding;
};

struct SensorGridOutput
{
    float energyDensity;
    float freeCellDensity;
    uint solid;
    uint area;
    uint block;
    uint padding;
};

kernel void probeSensorGrid(
    device const SensorDensitySlot* densities [[buffer(0)]],
    device const atomic_uint* tiles [[buffer(1)]],
    device const atomic_uint* blocks [[buffer(2)]],
    device const SensorGridQuery* queries [[buffer(3)]],
    device SensorGridOutput* output [[buffer(4)]],
    constant SensorGridParameters& parameters [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    auto query = queries[index];
    auto position = wrapPosition(query.position, parameters.physics.worldSize);
    output[index] = {
        sensorEnergyDensity(densities, query.position, parameters),
        sensorFreeCellDensity(densities, query.position, query.colors, parameters),
        uint(sensorHasSolid(tiles, int2(floor(query.position)), parameters)),
        uint(sensorHasSolidInArea(tiles, query.minimum, query.maximum, parameters)),
        uint(sensorHasSolidNearBlockOf(blocks, position, parameters)),
        0};
}
