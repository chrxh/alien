#pragma once

#include <atomic>

#include <Data/CellTypeConstants.h>
#include <Data/Colors.h>

#include <Engine/Interface/ArraySizesForGpuEntities.h>
#include <Engine/Interface/KernelLaunchSettings.h>

#include "CudaNumberGenerator.cuh"
#include "EnergyParticleGrid.cuh"
#include "ObjectGrid.cuh"
#include "Operations.cuh"
#include "PreprocessedSimulationData.cuh"
#include "SolidGrid.cuh"
#include "WorldGeometry.cuh"

struct SimulationData
{
    // World and grids
    uint64_t* timestep;
    WorldGeometry world;
    ObjectGrid objectGrid;
    EnergyParticleGrid energyParticleGrid;
    SolidGrid solidGrid;

    // Entities
    Entities entities;
    Entities tempEntities;

    // Additional data for cell functions
    double* externalEnergy;
    float* externalEnergyParameter;  // SimulationParameters::externalEnergy, kept on the device to avoid a readback after each timestep
    uint32_t* numConstructorsNeedingEnergyByColor;
    float* externalEnergyInflowPerConstructorByColor;
    uint32_t* numSpawnedSeedsNeedingEnergyByColor;
    float* externalEnergyInflowPerSpawnedSeedByColor;
    PreprocessedSimulationData preprocessedSimulationData;

    // Temporary memory for operations, its size follows from the maximum numbers of entries (heuristics)
    __host__ __device__ __inline__ static int calcMaxStructuralOperations(int numObjects) { return 1000 + numObjects / 2; }
    __host__ __device__ __inline__ static int calcMaxSensorScanResults(int numObjects) { return 1000 + numObjects * 4; }
    __host__ __device__ __inline__ static int calcMaxAttackerTargets(int numObjects) { return 1000 + numObjects * 8; }
    Heap processMemory;
    UnmanagedArray<StructuralOperation> structuralOperations;
    UnmanagedArray<CellTypeOperation> cellTypeOperations[CellType_Count];
    Array<EnergyFlow> energyFlows;                   // Same order as entities.objects
    UnmanagedArray<int> energyParticlesNearSolids;   // Indices into entities.energies
    UnmanagedArray<int> energyParticlesWithContact;  // Indices into entities.energies
    UnmanagedArray<GenomeMutation> genomeMutations;
    UnmanagedArray<uint64_t> sensorScanResults;  // Packed matches, same number of entries for each sensor
    UnmanagedArray<AttackerTarget> attackerTargets;
    UnmanagedArray<int> firstAttackerTargets;  // Indices into attackerTargets, same order as the operations of the attackers

    // Number generators
    CudaNumberGenerator primaryNumberGen;
    CudaNumberGenerator
        secondaryNumberGen;  // Secondary random number generator used in combination with the primary generator for evaluating very low probabilities

    void init(int2 const& worldSize, uint64_t timestep);
    bool shouldResize(ArraySizesForGpuEntities const& sizeDelta, bool memoryExhausted);
    ArraySizesForGpuEntities getNumEntries() const;
    ArraySizesForGpuEntities getCapacities() const;
    void setTempCapacities(ArraySizesForGpuEntities const& capacities);
    void resizeTempObjects(ArraySizesForGpuEntities const& size, bool memoryExhausted);
    void resizeObjectsAndTempObjects(ArraySizesForGpuEntities const& size);
    void resizeObjectsByMatchingTempObjects();
    bool isEmpty();
    void free();

private:
    void resizeAuxiliaryData();

    template <typename Entity>
    void resizeTargetIntern(Array<Entity> const& sourceArray, Array<Entity>& targetArray, uint64_t additionalEntities, bool memoryExhausted);
};
