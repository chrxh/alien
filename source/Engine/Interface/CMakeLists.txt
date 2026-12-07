
add_library(EngineInterface
    AsyncGeometryTransfer.cpp
    AsyncGeometryTransfer.h
    ArraySizesForGpuEntities.h
    ArraySizesForTOs.h
    Definitions.h
    GeometryBuffers.cpp
    GeometryBuffers.h
    GeometryStorage.h
    GeometrySceneSource.h
    InspectedEntityIds.h
    KernelLaunchSettings.h
    PerlinNoiseSource.h
    PreviewSimulationSettings.cpp
    PreviewSimulationSettings.h
    SelectionSceneSource.h
    SelectionShallowData.h
    SettingsForSimulation.h
    ShallowUpdateSelectionData.h
    SimulationFacade.cpp
    SimulationFacade.h
    SimulationGeometryExtractor.cpp
    SimulationGeometryExtractor.h
    SimulationSelection.cpp
    SimulationSelection.h
    SimulationWorker.h
    SimulationParameterChanges.cpp
    SimulationParameterChanges.h
    SimulationParametersUpdateConfig.h
    StatisticsConverterService.cpp
    StatisticsConverterService.h
    StatisticsEntry.h
    StatisticsHistoryService.cpp
    StatisticsHistoryService.h
    TemporalControlService.cpp
    TemporalControlService.h)

target_link_libraries(EngineInterface Base)
target_link_libraries(EngineInterface Data)
target_link_libraries(EngineInterface PersisterInterface)

target_link_libraries(EngineInterface Boost::boost)

target_precompile_headers(EngineInterface PRIVATE
    <algorithm>
    <array>
    <cmath>
    <cstdint>
    <functional>
    <map>
    <memory>
    <numeric>
    <optional>
    <ranges>
    <set>
    <string>
    <unordered_map>
    <unordered_set>
    <variant>
    <vector>
)

if (MSVC)
    target_compile_options(EngineInterface PRIVATE "/MP")
endif()
