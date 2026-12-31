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

    // Additional data for cell functions
    double* externalEnergy;
    float* externalEnergyParameter;  // SimulationParameters::externalEnergy, kept on the device to avoid a readback after each timestep
    uint32_t* numConstructorsNeedingEnergyByColor;
    float* externalEnergyInflowPerConstructorByColor;
    uint32_t* numSpawnedSeedsNeedingEnergyByColor;
    float* externalEnergyInflowPerSpawnedSeedByColor;
    PreprocessedSimulationData preprocessedSimulationData;

    // Results of the physics, same order as entities.objects. Dense arrays are faster to write than the members of the objects.
    Array<float2> forces;
    Array<float2> previousForces;  // From the first half of the timestep

    // Temporary memory for operations, its size follows from the maximum numbers of entries (heuristics)
    __host__ __device__ __inline__ static int calcMaxStructuralOperations(int numObjects) { return 1000 + numObjects / 2; }
    __host__ __device__ __inline__ static int calcMaxSensorScanResults(int numObjects) { return 1000 + numObjects * 4; }
    __host__ __device__ __inline__ static int calcMaxSensorDetections(int numObjects) { return 1000 + numObjects * 2; }
    __host__ __device__ __inline__ static int calcMaxAttackerTargets(int numObjects) { return 1000 + numObjects * 8; }
    __host__ __device__ __inline__ static int calcMaxFirstAttackerTargets(int numObjects) { return 1000 + numObjects * 4; }
    Heap processMemory;
    UnmanagedArray<StructuralOperation> structuralOperations;
    UnmanagedArray<Object*> objectsWithConnectionsToDelete;
    UnmanagedArray<Object*> changingCells;  // Cells whose state or front angle changes in the timestep
    UnmanagedArray<Object*> rigidSolids;    // Only filled if the simulation contains rigid solids
    UnmanagedArray<CellTypeOperation> cellTypeOperations[CellType_Count];
    Array<EnergyFlow> energyFlows;                   // Same order as entities.objects
    UnmanagedArray<int> energyParticlesNearSolids;   // Indices into entities.energies
    UnmanagedArray<int> energyParticlesWithContact;  // Indices into entities.energies
    UnmanagedArray<GenomeMutation> genomeMutations;
    UnmanagedArray<uint64_t> sensorScanResults;  // Packed matches, same number of entries for each sensor
    UnmanagedArray<SensorDetection> sensorDetections;
    UnmanagedArray<int> firstSensorDetections;  // Indices into sensorDetections for each hash value
    UnmanagedArray<AttackerTarget> attackerTargets;
    UnmanagedArray<int> firstAttackerTargets;  // Indices into attackerTargets, same number of entries for each attacker
    UnmanagedArray<SoftContact> softContacts;  // Uses the memory of attackerTargets, which are only needed after the physics
    UnmanagedArray<Object*> remainingObjects;
    UnmanagedArray<Energy*> remainingEnergies;
    UnmanagedArray<SpawningPoint*> remainingSpawningPoints;

    // Number generators
    CudaNumberGenerator primaryNumberGen;
    CudaNumberGenerator
        secondaryNumberGen;  // Secondary random number generator used in combination with the primary generator for evaluating very low probabilities

    void init(int2 const& worldSize, uint64_t timestep);
    bool shouldResize(ArraySizesForGpuEntities const& sizeDelta, bool memoryExhausted);
    ArraySizesForGpuEntities getNumEntries() const;
    ArraySizesForGpuEntities getCapacities() const;
    ArraySizesForGpuEntities calcEnlargedCapacities(ArraySizesForGpuEntities const& sizeDelta, bool memoryExhausted) const;
    void resizeEmptyArrays(ArraySizesForGpuEntities const& size);
    void resizeAuxiliaryData();
    void free();

    __device__ __inline__ uint64_t getTimestep() const { return CounterHelper::load(timestep); }
};
