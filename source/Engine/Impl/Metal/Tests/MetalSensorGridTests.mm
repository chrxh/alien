#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Engine/Impl/Metal/MetalTypes.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "MetalSensorGridSource.h"

using namespace AlienMetal;

namespace
{
    struct alignas(8) Int2
    {
        Int x;
        Int y;
    };

    struct Query
    {
        Float2 position;
        Int2 minimum;
        Int2 maximum;
        UInt colors;
        UInt padding = 0;
    };

    struct Output
    {
        float energyDensity;
        float freeCellDensity;
        UInt solid;
        UInt area;
        UInt block;
        UInt padding;
    };

    static_assert(sizeof(Query) == 32 && alignof(Query) == 8);
    static_assert(sizeof(Output) == 24);

    void require(bool condition, std::string const& message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    UInt wrap(int value, UInt size)
    {
        auto result = value % int(size);
        return UInt(result < 0 ? result + int(size) : result);
    }

    struct Scene
    {
        UInt width;
        UInt height;
        std::vector<Particle> particles;
        std::vector<ParticleProperties> properties;
        std::vector<EnergyParticle> energies;

        void add(Float2 position, UInt type, UInt color = 0)
        {
            particles.push_back({position, {}, 0, 0, 0, 0});
            properties.push_back({type, 0, 0, 0, color});
        }
    };

    struct CpuGrid
    {
        Scene const& scene;
        std::vector<UInt> occupancy;
        std::vector<float> energy;
        std::vector<UInt64> freeCellsFirst;
        std::vector<UInt64> freeCellsSecond;
        std::vector<Int2> solids;

        int densityIndex(Float2 position) const
        {
            auto index = int(position.x) / 8 + int(position.y) / 8 * int(scene.width / 8);
            return index >= 0 && index < int(energy.size()) ? index : -1;
        }

        explicit CpuGrid(Scene const& input)
            : scene(input)
            , occupancy(std::size_t(input.width) * input.height)
            , energy(std::size_t(input.width / 8) * (input.height / 8))
            , freeCellsFirst(energy.size())
            , freeCellsSecond(energy.size())
        {
            for (std::size_t i = 0; i < input.particles.size(); ++i)
            {
                auto position = input.particles.at(i).position;
                if (input.properties.at(i).type == SOLID_PARTICLE)
                {
                    auto x = wrap(int(std::floor(position.x)), scene.width);
                    auto y = wrap(int(std::floor(position.y)), scene.height);
                    occupancy.at(x + std::size_t(y) * scene.width) = 1;
                    solids.push_back({Int(x), Int(y)});
                }
                auto slot = densityIndex(position);
                if (input.properties.at(i).type == FREE_CELL_PARTICLE && slot >= 0)
                {
                    auto color = input.properties.at(i).color % COLOR_COUNT;
                    if (color < 8)
                    {
                        freeCellsFirst.at(slot) += UInt64(1) << (color * 8);
                        freeCellsSecond.at(slot) += UInt64(1) << 16;
                    }
                    else
                    {
                        freeCellsSecond.at(slot) += (UInt64(1) << ((color - 8) * 8)) | (UInt64(1) << 16);
                    }
                }
            }
            for (auto const& particle : input.energies)
            {
                auto slot = densityIndex(particle.position);
                if (slot >= 0)
                {
                    energy.at(slot) += particle.energy;
                }
            }
        }

        Output query(Query const& query) const
        {
            Output result{};
            auto slot = densityIndex(query.position);
            if (slot >= 0)
            {
                result.energyDensity = energy.at(slot) / 64;
                auto first = freeCellsFirst.at(slot);
                auto second = freeCellsSecond.at(slot);
                if (query.colors == 0x3ff)
                {
                    result.freeCellDensity = float((second >> 16) & 0xff) / 64;
                }
                else
                {
                    for (UInt color = 0; color < COLOR_COUNT; ++color)
                    {
                        if ((query.colors & (1u << color)) != 0)
                        {
                            auto count = color < 8 ? (first >> (8 * color)) & 0xff : (second >> (8 * (color - 8))) & 0xff;
                            result.freeCellDensity += float(count) / 64;
                        }
                    }
                }
            }
            auto pointX = wrap(int(std::floor(query.position.x)), scene.width);
            auto pointY = wrap(int(std::floor(query.position.y)), scene.height);
            result.solid = occupancy.at(pointX + std::size_t(pointY) * scene.width);
            for (int y = query.minimum.y; y <= query.maximum.y && result.area == 0; ++y)
            {
                for (int x = query.minimum.x; x <= query.maximum.x; ++x)
                {
                    if (occupancy.at(wrap(x, scene.width) + std::size_t(wrap(y, scene.height)) * scene.width) != 0)
                    {
                        result.area = 1;
                        break;
                    }
                }
            }
            auto blockX = pointX / 32;
            auto blockY = pointY / 32;
            if (blockX == (scene.width - 1) / 32 || blockY == (scene.height - 1) / 32)
            {
                result.block = 1;
            }
            for (auto solid : solids)
            {
                for (int y = -1; y <= 1; ++y)
                {
                    for (int x = -1; x <= 1; ++x)
                    {
                        if (wrap(solid.x + x, scene.width) / 32 == blockX && wrap(solid.y + y, scene.height) / 32 == blockY)
                        {
                            result.block = 1;
                        }
                    }
                }
            }
            return result;
        }
    };

    class Gpu
    {
    public:
        id<MTLDevice> device;
        id<MTLCommandQueue> queue;
        id<MTLLibrary> library;

        Gpu()
        {
            device = MTLCreateSystemDefaultDevice();
            require(device != nil, "No Metal GPU is available");
            queue = [device newCommandQueue];
            require(queue != nil, "Could not create the sensor grid queue");
            auto options = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *))
            {
                options.languageVersion = MTLLanguageVersion3_2;
                options.mathMode = MTLMathModeSafe;
            }
            else
            {
                throw std::runtime_error("Sensor grid tests require macOS 15 or newer");
            }
            NSError* error = nil;
            library = [device newLibraryWithSource:[NSString stringWithUTF8String:METAL_SENSOR_GRID_SOURCE] options:options error:&error];
            require(library != nil, "Could not compile the sensor grid kernels: " + std::string(error == nil ? "unknown error" : error.localizedDescription.UTF8String));
        }

        id<MTLBuffer> buffer(std::size_t size)
        {
            auto result = [device newBufferWithLength:std::max(size, std::size_t(48)) options:MTLResourceStorageModeShared];
            require(result != nil, "Could not allocate the sensor grid buffer");
            return result;
        }

        template <typename T>
        id<MTLBuffer> copy(std::vector<T> const& values)
        {
            auto result = buffer(values.size() * sizeof(T));
            if (!values.empty())
            {
                std::memcpy(result.contents, values.data(), values.size() * sizeof(T));
            }
            return result;
        }

        void encode(id<MTLCommandBuffer> commands, NSString* name, UInt count,
            std::initializer_list<id<MTLBuffer>> buffers, SensorGridParameters const& parameters)
        {
            if (count == 0)
            {
                return;
            }
            NSError* error = nil;
            auto function = [library newFunctionWithName:name];
            require(function != nil, "Missing sensor grid function");
            auto pipeline = [device newComputePipelineStateWithFunction:function error:&error];
            require(pipeline != nil, "Could not create the sensor grid pipeline");
            auto encoder = [commands computeCommandEncoder];
            require(encoder != nil, "Could not create the sensor grid encoder");
            [encoder setComputePipelineState:pipeline];
            UInt index = 0;
            for (auto buffer : buffers)
            {
                [encoder setBuffer:buffer offset:0 atIndex:index++];
            }
            [encoder setBytes:&parameters length:sizeof(parameters) atIndex:index];
            auto groupSize = std::min(NSUInteger(count), std::min(pipeline.maxTotalThreadsPerThreadgroup, pipeline.threadExecutionWidth * 4));
            [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(groupSize, 1, 1)];
            [encoder endEncoding];
        }

        void finish(id<MTLCommandBuffer> commands)
        {
            [commands commit];
            [commands waitUntilCompleted];
            require(commands.status == MTLCommandBufferStatusCompleted,
                "Sensor grid GPU submission failed: " + std::string(commands.error == nil ? "unknown error" : commands.error.localizedDescription.UTF8String));
        }
    };

    struct Grid
    {
        Gpu& gpu;
        SensorGridParameters parameters{};
        id<MTLBuffer> densities;
        id<MTLBuffer> tiles;
        id<MTLBuffer> blocks;
        UInt resetCount;

        Grid(Gpu& context, UInt width, UInt height) : gpu(context)
        {
            parameters.physics.worldSize = {float(width), float(height)};
            parameters.physics.gridWidth = width;
            parameters.physics.gridHeight = height;
            parameters.physics.gridCellCount = width * height;
            auto densityCount = (width / 8) * (height / 8);
            auto tileCount = ((width + 24) / 8) * ((height + 24) / 8) * 2;
            auto blockCount = ((width + 31) / 32) * ((height + 31) / 32);
            densities = gpu.buffer(std::size_t(densityCount) * sizeof(SensorDensitySlot));
            tiles = gpu.buffer(std::size_t(tileCount) * sizeof(UInt));
            blocks = gpu.buffer(std::size_t(blockCount) * sizeof(UInt));
            resetCount = std::max({densityCount, tileCount, blockCount});
        }

        void reset(id<MTLCommandBuffer> commands)
        {
            gpu.encode(commands, @"resetSensorGrid", resetCount, {densities, tiles, blocks}, parameters);
        }

        void fill(Scene const& scene, Scene const* densityScene = nullptr)
        {
            require(scene.width == parameters.physics.gridWidth && scene.height == parameters.physics.gridHeight, "Scene dimensions must match the grid");
            auto commands = [gpu.queue commandBuffer];
            auto particles = gpu.copy(scene.particles);
            auto properties = gpu.copy(scene.properties);
            parameters.physics.particleCount = UInt(scene.particles.size());
            reset(commands);
            gpu.encode(commands, @"fillSensorSolidGrid", parameters.physics.particleCount, {particles, properties, tiles, blocks}, parameters);
            auto const& density = densityScene == nullptr ? scene : *densityScene;
            auto densityParticles = gpu.copy(density.particles);
            auto densityProperties = gpu.copy(density.properties);
            parameters.physics.particleCount = UInt(density.particles.size());
            gpu.encode(commands, @"fillSensorFreeCellDensity", parameters.physics.particleCount, {densityParticles, densityProperties, densities}, parameters);
            auto energies = gpu.copy(density.energies);
            parameters.energyCount = UInt(density.energies.size());
            gpu.encode(commands, @"fillSensorEnergyDensity", parameters.energyCount, {energies, densities}, parameters);
            gpu.finish(commands);
        }

        std::vector<Output> query(std::vector<Query> const& queries)
        {
            auto commands = [gpu.queue commandBuffer];
            auto input = gpu.copy(queries);
            auto output = gpu.buffer(queries.size() * sizeof(Output));
            gpu.encode(commands, @"probeSensorGrid", UInt(queries.size()), {densities, tiles, blocks, input, output}, parameters);
            gpu.finish(commands);
            std::vector<Output> result(queries.size());
            if (!result.empty())
            {
                std::memcpy(result.data(), output.contents, result.size() * sizeof(Output));
            }
            return result;
        }
    };

    std::vector<Query> randomQueries(Scene const& scene, UInt count = 1000)
    {
        std::mt19937 random(42);
        std::vector<Query> queries;
        for (UInt i = 0; i < count; ++i)
        {
            auto x = Int(random() % (scene.width + 32)) - 16;
            auto y = Int(random() % (scene.height + 32)) - 16;
            auto width = Int(random() % 17);
            auto height = Int(random() % 17);
            auto colors = i % 2 == 0 ? 0x3ffu : UInt(random() % 1024);
            queries.push_back({{float(x) + 0.25f, float(y) + 0.5f}, {x, y}, {x + width, y + height}, colors});
        }
        return queries;
    }

    void compare(Grid& gpu, Scene const& scene, std::vector<Query> const& queries)
    {
        CpuGrid cpu(scene);
        auto output = gpu.query(queries);
        for (std::size_t i = 0; i < queries.size(); ++i)
        {
            auto expected = cpu.query(queries.at(i));
            auto actual = output.at(i);
            auto prefix = "Query " + std::to_string(i) + ": ";
            require(actual.energyDensity == expected.energyDensity, prefix + "energy density differs");
            require(actual.freeCellDensity == expected.freeCellDensity, prefix + "free-cell density differs");
            require(actual.solid == expected.solid, prefix + "solid occupancy differs");
            require(actual.area == expected.area, prefix + "solid area occupancy differs");
            require(actual.block == expected.block, prefix + "solid coarse occupancy differs");
        }
    }

    Scene randomScene(UInt width, UInt height)
    {
        Scene result{width, height, {}, {}, {}};
        std::mt19937 random(2026);
        for (UInt i = 0; i < 4096; ++i)
        {
            Float2 position{float(random() % width) + 0.125f, float(random() % height) + 0.875f};
            result.add(position, i % 4, UInt(random() % 23));
            result.energies.push_back({position, {}, float(random() % 16) / 8, i % COLOR_COUNT});
        }
        return result;
    }

    void randomGridsMatchBruteForce(Gpu& gpu)
    {
        for (auto size : std::array<Int2, 8>{{{1, 1}, {7, 9}, {8, 8}, {17, 25}, {32, 65}, {65, 129}, {128, 128}, {257, 193}}})
        {
            auto scene = randomScene(UInt(size.x), UInt(size.y));
            Grid grid(gpu, scene.width, scene.height);
            grid.fill(scene);
            compare(grid, scene, randomQueries(scene));
        }
    }

    void everyColorMaskAndPackedOverflowMatch(Gpu& gpu)
    {
        Scene scene{128, 128, {}, {}, {}};
        std::array<UInt, COLOR_COUNT> counts{256, 2, 510, 3, 0, 1, 257, 511, 256, 513};
        for (UInt color = 0; color < COLOR_COUNT; ++color)
        {
            for (UInt i = 0; i < counts.at(color); ++i)
            {
                scene.add({24, 24}, FREE_CELL_PARTICLE, color);
            }
        }
        Grid grid(gpu, scene.width, scene.height);
        grid.fill(scene);
        std::vector<Query> queries;
        for (UInt mask = 0; mask < 1024; ++mask)
        {
            queries.push_back({{24, 24}, {24, 24}, {24, 24}, mask});
        }
        compare(grid, scene, queries);
        auto output = grid.query({{{24, 24}, {24, 24}, {24, 24}, 1}, {{24, 24}, {24, 24}, {24, 24}, 2}});
        require(output.at(0).freeCellDensity == 0, "A packed color count must wrap after 255");
        require(output.at(1).freeCellDensity == 3.0f / 64, "Packed overflow must carry into the next color");
    }

    void simultaneousWritesAndFullCounterWrapMatch(Gpu& gpu)
    {
        Scene scene{64, 64, {}, {}, {}};
        for (UInt i = 0; i < 65539; ++i)
        {
            scene.add({10, 10}, FREE_CELL_PARTICLE, 9);
            scene.energies.push_back({{10, 10}, {}, 0.125f, 0});
        }
        Grid grid(gpu, scene.width, scene.height);
        grid.fill(scene);
        std::vector<Query> queries;
        for (UInt mask : {0u, 1u, 256u, 512u, 1023u})
        {
            queries.push_back({{10, 10}, {10, 10}, {10, 10}, mask});
        }
        compare(grid, scene, queries);
    }

    void tileEdgesAndPeriodicAreasMatch(Gpu& gpu)
    {
        Scene scene{97, 99, {}, {}, {}};
        for (auto position : std::array<Float2, 10>{{{0, 0}, {96.99f, 98.99f}, {7, 7}, {8, 8}, {31, 31}, {32, 32}, {63, 63}, {64, 64}, {-1, -1}, {194, 198}}})
        {
            scene.add(position, SOLID_PARTICLE);
            scene.add(position, CELL_PARTICLE);
        }
        Grid grid(gpu, scene.width, scene.height);
        grid.fill(scene);
        auto queries = randomQueries(scene, 5000);
        for (Int y = -16; y < 115; ++y)
        {
            queries.push_back({{0, float(y)}, {-8, y}, {8, y}, 0});
            queries.push_back({{96, float(y)}, {88, y}, {104, y}, 0});
        }
        compare(grid, scene, queries);
    }

    void emptyBlocksAndCutOffBoundaryBlocksMatch(Gpu& gpu)
    {
        Scene scene{128, 128, {}, {}, {}};
        scene.add({31.5f, 31.5f}, SOLID_PARTICLE);
        scene.add({70, 70}, CELL_PARTICLE);
        Grid grid(gpu, scene.width, scene.height);
        grid.fill(scene);
        std::vector<Query> queries;
        for (Int y = 0; y < 128; ++y)
        {
            for (Int x = 0; x < 128; ++x)
            {
                queries.push_back({{float(x), float(y)}, {x, y}, {x, y}, 0});
            }
        }
        compare(grid, scene, queries);
        auto output = grid.query({{{70, 70}, {70, 70}, {70, 70}, 0}, {{127, 127}, {127, 127}, {127, 127}, 0}});
        require(output.at(0).block == 0, "A distant interior block should be empty");
        require(output.at(1).block == 1, "The final row and column of blocks are conservatively occupied");
    }

    void resetClearsPreviousFrame(Gpu& gpu)
    {
        auto scene = randomScene(128, 128);
        Grid grid(gpu, scene.width, scene.height);
        grid.fill(scene);
        compare(grid, scene, randomQueries(scene));
        Scene empty{128, 128, {}, {}, {}};
        grid.fill(empty);
        compare(grid, empty, randomQueries(empty));
        scene.add({96, 96}, SOLID_PARTICLE);
        grid.fill(scene);
        compare(grid, scene, randomQueries(scene));
    }

    void densityAndSolidSnapshotsCanUseDifferentStages(Gpu& gpu)
    {
        Scene before{128, 128, {}, {}, {}};
        before.add({16, 16}, SOLID_PARTICLE);
        before.add({24, 24}, FREE_CELL_PARTICLE, 4);
        before.energies.push_back({{32, 32}, {}, 10, 0});
        auto after = before;
        after.particles.at(0).position = {96, 96};
        after.particles.at(1).position = {48, 48};
        after.energies.at(0).position = {64, 64};
        Grid grid(gpu, before.width, before.height);
        grid.fill(before, &after);
        auto expected = after;
        expected.particles.at(0).position = before.particles.at(0).position;
        auto queries = randomQueries(before);
        for (auto position : {Float2{16, 16}, Float2{24, 24}, Float2{32, 32}, Float2{48, 48}, Float2{64, 64}, Float2{96, 96}})
        {
            queries.push_back({position, {Int(position.x), Int(position.y)}, {Int(position.x), Int(position.y)}, 1023});
        }
        compare(grid, expected, queries);
    }

    void truncatedDensityCoordinatesMatchCuda(Gpu& gpu)
    {
        Scene scene{17, 25, {}, {}, {}};
        for (auto position : {Float2{-0.5f, 0}, Float2{-7.9f, 0}, Float2{16.5f, 0}, Float2{0, 24.5f}, Float2{0, 8}})
        {
            scene.add(position, FREE_CELL_PARTICLE);
            scene.energies.push_back({position, {}, 1, 0});
        }
        Grid grid(gpu, scene.width, scene.height);
        grid.fill(scene);
        std::vector<Query> queries;
        for (Int y = -26; y <= 50; ++y)
        {
            for (Int x = -18; x <= 34; ++x)
            {
                queries.push_back({{float(x) + 0.5f, float(y) + 0.5f}, {x, y}, {x, y}, 1023});
            }
        }
        compare(grid, scene, queries);
    }
}

int main()
{
    @autoreleasepool
    {
        try
        {
            Gpu gpu;
            std::vector<std::pair<std::string, std::function<void(Gpu&)>>> tests{
                {"Random grids match brute force", randomGridsMatchBruteForce},
                {"All color masks and packed overflow", everyColorMaskAndPackedOverflowMatch},
                {"Concurrent writes and total counter wrap", simultaneousWritesAndFullCounterWrapMatch},
                {"Tile edges and periodic areas", tileEdgesAndPeriodicAreasMatch},
                {"Empty and boundary coarse blocks", emptyBlocksAndCutOffBoundaryBlocksMatch},
                {"Reset across populated and empty frames", resetClearsPreviousFrame},
                {"Independent solid and density snapshot stages", densityAndSolidSnapshotsCanUseDifferentStages},
                {"Truncated density coordinates", truncatedDensityCoordinatesMatchCuda}};
            for (auto const& [name, test] : tests)
            {
                test(gpu);
                std::cout << "PASS " << name << '\n';
            }
            std::cout << tests.size() << " sensor grid checks passed\n";
        }
        catch (std::exception const& error)
        {
            std::cerr << "FAIL " << error.what() << '\n';
            return 1;
        }
    }
}
