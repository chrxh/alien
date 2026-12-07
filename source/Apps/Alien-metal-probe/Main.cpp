#include <Engine/Impl/Metal/MetalPhysics.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace AlienMetal;

namespace
{
    UInt parseCount(char const* argument, UInt maximum)
    {
        std::string_view text(argument);
        UInt value = 0;
        auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (error != std::errc{} || end != text.data() + text.size() || value == 0 || value > maximum)
        {
            throw std::invalid_argument("Counts must be positive integers within the supported range");
        }
        return value;
    }
}

int main(int argc, char** argv)
{
    try
    {
        if (argc > 4)
        {
            throw std::invalid_argument("Usage: alien-metal-probe [particles: 1..262144] [steps: 1..100000] [spring|fluid]");
        }
        auto count = argc > 1 ? parseCount(argv[1], 262144) : 16384u;
        auto steps = argc > 2 ? parseCount(argv[2], 100000) : 100u;
        auto mode = argc > 3 ? std::string_view(argv[3]) : std::string_view("spring");
        if (mode != "spring" && mode != "fluid")
        {
            throw std::invalid_argument("The Metal probe supports spring or fluid mode");
        }
        auto fluidMode = mode == "fluid";
        auto columns = UInt(std::ceil(std::sqrt(float(count))));
        PhysicsSettings settings;
        settings.worldWidth = std::max(4u, columns + 2);
        settings.worldHeight = std::max(4u, (count + columns - 1) / columns + 2);
        settings.timestepSize = 0.05f;
        settings.neighborRadius = 1;
        settings.enableAngularForces = false;
        settings.enableFluidForces = fluidMode;

        std::vector<Particle> particles;
        std::vector<Connection> connections;
        std::vector<ParticleProperties> properties(count, ParticleProperties{fluidMode ? UInt(FLUID_PARTICLE) : UInt(SOLID_PARTICLE), 0, 0, 0});
        particles.reserve(count);
        connections.reserve(std::size_t(count) * 4);
        for (UInt i = 0; i < count; ++i)
        {
            auto start = UInt(connections.size());
            if (!fluidMode && i % columns > 0)
            {
                connections.push_back({i - 1, 1, 0});
            }
            if (!fluidMode && i % columns + 1 < columns && i + 1 < count)
            {
                connections.push_back({i + 1, 1, 0});
            }
            if (!fluidMode && i >= columns)
            {
                connections.push_back({i - columns, 1, 0});
            }
            if (!fluidMode && i + columns < count)
            {
                connections.push_back({i + columns, 1, 0});
            }
            particles.push_back({
                {float(i % columns) + 0.5f, float(i / columns) + 0.5f},
                {0.02f * std::sin(float(i)), 0.02f * std::cos(float(i))},
                1,
                0,
                start,
                UInt(connections.size()) - start});
        }

        MetalPhysics physics(settings);
        physics.setParticles(particles, connections, properties);
        physics.step();
        auto start = std::chrono::steady_clock::now();
        physics.step(steps);
        auto duration = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        auto result = physics.getParticles();
        for (auto const& particle : result)
        {
            if (!std::isfinite(particle.position.x) || !std::isfinite(particle.position.y)
                || !std::isfinite(particle.velocity.x) || !std::isfinite(particle.velocity.y))
            {
                throw std::runtime_error("The Metal simulation produced non-finite state");
            }
        }
        auto analysis = physics.analyzeGrid();
        if (analysis.entryCount != count)
        {
            throw std::runtime_error("The Metal spatial grid lost particles");
        }
        std::cout << (fluidMode ? "Metal SPH fluid physics prototype\n" : "Metal spring physics prototype\n")
                  << "Device: " << physics.getDeviceName() << '\n'
                  << "Particles: " << count << ", directed connections: " << connections.size() << '\n'
                  << "Timed steps: " << steps << ", elapsed seconds: " << duration << '\n'
                  << "Steps per second: " << double(steps) / duration << '\n'
                  << "Spatial grid entries: " << analysis.entryCount << '\n';
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
