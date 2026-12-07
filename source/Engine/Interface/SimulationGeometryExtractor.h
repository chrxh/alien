#pragma once

#include <cstdint>
#include <memory>
#include <unordered_map>

#include <boost/unordered/unordered_flat_map.hpp>

#include <Data/Descs.h>

#include "GeometryBuffers.h"
#include "GeometrySceneSource.h"
#include "SettingsForSimulation.h"

class SimulationGeometryExtractor
{
public:
    SimulationGeometryExtractor();
    ~SimulationGeometryExtractor();
    SimulationGeometryExtractor(SimulationGeometryExtractor const& other);
    SimulationGeometryExtractor& operator=(SimulationGeometryExtractor const& other);
    SimulationGeometryExtractor(SimulationGeometryExtractor&& other) noexcept;
    SimulationGeometryExtractor& operator=(SimulationGeometryExtractor&& other) noexcept;

    void reset(ContentDesc const& scene = {});
    void updateScene(ContentDesc const& scene);
    void copySource(
        GeometryBuffers const& buffers,
        GeometrySceneSource const& scene,
        SettingsForSimulation const& settings,
        uint64_t timestep,
        GeometryRequest const& request);
    void copy(
        GeometryBuffers const& buffers,
        ContentDesc const& scene,
        SettingsForSimulation const& settings,
        uint64_t timestep,
        GeometryRequest const& request,
        std::unordered_map<uint64_t, GeometryObjectState> const& states = {});

private:
    struct Workspace;
    struct RenderedActivity
    {
        uint8_t value = 0;
        bool live = false;
        uint16_t timestep = 0;
    };
    void clearLiveFlags();
    boost::unordered_flat_map<uint64_t, RenderedActivity> _activities;
    std::unique_ptr<Workspace> _workspace;
};
