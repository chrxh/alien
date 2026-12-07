#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Engine/Impl/Metal/MetalPhysics.h>

#include <iostream>
#include <stdexcept>
#include <vector>

using namespace AlienMetal;

int main()
{
    @autoreleasepool
    {
        try
        {
            auto device = MTLCreateSystemDefaultDevice();
            if (device == nil)
            {
                throw std::runtime_error("No Metal device is available");
            }
            PhysicsSettings settings;
            settings.worldWidth = 128;
            settings.worldHeight = 128;
            MetalPhysics physics(settings);
            std::vector<Particle> particles(4096);
            for (std::size_t i = 0; i < particles.size(); ++i)
            {
                particles.at(i).position = {float(i % 64), float(i / 64)};
            }
            auto read = [&]
            {
                auto view = physics.getSceneView();
                if (view.particles.size() != particles.size() || view.particles.front().position.x != 0 || physics.getParticles().size() != particles.size()
                    || physics.getObjectIds().size() != particles.size() || physics.getNeuralNetworks().size() != particles.size())
                {
                    throw std::runtime_error("Metal readback changed the uploaded population");
                }
            };
            physics.setParticles(particles, {});
            read();
            auto initial = device.currentAllocatedSize;
            for (int i = 0; i < 6; ++i)
            {
                physics.setParticles(particles, {});
                read();
            }
            auto retained = device.currentAllocatedSize;
            std::cout << "Initial Metal bytes: " << initial << ", after repeated readback/replacement: " << retained << '\n';
            if (retained > initial + 2 * 1024 * 1024)
            {
                throw std::runtime_error("Metal readback retained replaced buffers until the caller's autorelease pool drained");
            }
        }
        catch (std::exception const& error)
        {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    return 0;
}
