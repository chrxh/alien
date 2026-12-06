#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <Base/MathTypes.h>

#include "EngineConstants.h"

using namespace std::string_literals;

//***********
//* General *
//***********
namespace Channels
{
    auto constexpr CellTypeActivation = 0;
}

namespace Const
{
    auto constexpr DistanceAtHalfSignal = 128.0f;
}

namespace TelemetryInputs
{
    auto constexpr Energy = 0;
    auto constexpr Attacked = 1;
    auto constexpr Age = 2;
    auto constexpr Speed = 3;
}

using ObjectType = int;
enum ObjectType_
{
    ObjectType_Solid,
    ObjectType_Fluid,
    ObjectType_FreeCell,
    ObjectType_Cell,
    ObjectType_Count,
};

using CellType = int;
enum CellType_
{
    CellType_Base,
    CellType_Depot,
    CellType_Sensor,
    CellType_Generator,
    CellType_Attacker,
    CellType_Injector,
    CellType_Muscle,
    CellType_Defender,
    CellType_Reconnector,
    CellType_Detonator,
    CellType_Digestor,
    CellType_Memory,
    CellType_Communicator,
    CellType_Void,
    CellType_Count,
};

namespace Const
{
    std::vector<std::string> const CellTypeStrings = {
        "Base",
        "Depot",
        "Sensor",
        "Generator",
        "Attacker",
        "Injector",
        "Muscle",
        "Defender",
        "Reconnector",
        "Detonator",
        "Digestor",
        "Memory",
        "Communicator",
        "Void"};

    std::vector<std::string> const ObjectTypeStrings = {"Solid", "Fluid", "Free Cell", "Cell"};
}


using CellState = int;
enum CellState_
{
    CellState_Ready,
    CellState_UnderConstruction,
    CellState_BeingActivated,
    CellState_Dying,
    CellState_InstantDying,
    CellState_Count,
};

using ActivationFunction = uint8_t;
enum ActivationFunction_
{
    ActivationFunction_Tanh,
    ActivationFunction_BinaryStep,
    ActivationFunction_Identity,
    ActivationFunction_Abs,
    ActivationFunction_Gaussian,
    ActivationFunction_Mod,
    ActivationFunction_Count,
};

namespace Const
{
    std::vector<std::string> const ActivationFunctionStrings = {"Tanh", "Binary step", "Identity", "Absolute value", "Gaussian", "Mod"};

    auto constexpr ConnectionWeight_Min = -1.0f;
    auto constexpr ConnectionWeight_Max = 1.0f;
}

using CellEvent = uint8_t;
enum CellEvent_
{
    CellEvent_No,
    CellEvent_Attacking,
    CellEvent_Attacked,
    CellEvent_Detonation,
};

using SignalOrigin = uint8_t;
enum SignalOrigin_
{
    SignalOrigin_Unknown,
    SignalOrigin_Sensor,
};

//*************************
//* Constructor constants *
//*************************
namespace Channels
{
    auto constexpr ConstructorSuccess = 4;
}
namespace Const
{
    auto constexpr ConstructorAutoTriggerInterval_Min = 1;
    auto constexpr ConstructorAutoTriggerInterval_Default = 100;
    auto constexpr ConstructorConstructionAngle_Min = -180.0f;
    auto constexpr ConstructorConstructionAngle_Max = 180.0f;
    auto constexpr MaxGenesWithSeparation = 2;
    auto constexpr SeparatedCellDistance = 1.65f;  // In smoothing lengths, cells repel each other up to two smoothing lengths
}

using ConstructorShape = int;
enum ConstructorShape_
{
    ConstructorShape_Segment,
    ConstructorShape_Triangle,
    ConstructorShape_Rectangle,
    ConstructorShape_Hexagon,
    ConstructorShape_Tube,
    ConstructorShape_LargeLolli,
    ConstructorShape_SmallLolli,
    ConstructorShape_Zigzag,
    ConstructorShape_Count,
};

using CreatureState = int;
enum CreatureState_
{
    CreatureState_HostConfirmed,
    CreatureState_HostUnconfirmed,
};

using ProvideEnergy = uint8_t;
enum ProvideEnergy_
{
    ProvideEnergy_CellOnly = 0,
    ProvideEnergy_TransitiveCells = 1,
    ProvideEnergy_Free = 2,
    ProvideEnergy_Count = 3,
};

using ProvideEnergyGenome = uint8_t;
enum ProvideEnergyGenome_
{
    ProvideEnergyGenome_CellOnly = 0,
    ProvideEnergyGenome_TransitiveCells = 1,
    ProvideEnergyGenome_Count = 2,
};

static_assert(static_cast<int>(ProvideEnergy_CellOnly) == static_cast<int>(ProvideEnergyGenome_CellOnly));
static_assert(static_cast<int>(ProvideEnergy_TransitiveCells) == static_cast<int>(ProvideEnergyGenome_TransitiveCells));

namespace Const
{
    std::vector<std::string> const ConstructorShapeStrings = {"Segment", "Triangle", "Rectangle", "Hexagon", "Tube", "Large Lolli", "Small Lolli", "Zigzag"};
    std::vector<std::string> const ProvideEnergyStrings = {"Cell only", "Transitive cells", "Free"};
    std::vector<std::string> const ProvideEnergyGenomeStrings = {"Cell only", "Transitive cells"};
}

//******************
//* Gene constants *
//******************
namespace Const
{
    auto constexpr GeneStiffness_Min = 0.05f;
    auto constexpr GeneStiffness_Max = 1.0f;
    auto constexpr GeneConnectionDistance_Min = 0.5f;
    auto constexpr GeneConnectionDistance_Max = 1.5f;
}

//**********************
//* Mutation constants *
//**********************
using MutationState = int;
enum MutationState_
{
    MutationState_NotMutated,
    MutationState_MutationInProgress,
    MutationState_Mutated,
};


//************************
//* Generator constants *
//************************
namespace Channels
{
    auto constexpr GeneratorOutput = 0;
}
namespace Const
{
    auto constexpr GeneratorValue_Min = -2.0f;
    auto constexpr GeneratorValue_Max = 2.0f;
    auto constexpr GeneratorMinValue_Default = -1.0f;
    auto constexpr GeneratorMaxValue_Default = 1.0f;
    auto constexpr GeneratorAdditive_Default = false;
    auto constexpr GeneratorTimeOffset_Min = 0;
    auto constexpr GeneratorTimeOffset_Default = 0;
    auto constexpr GeneratorPeriod_Min = 1;
    auto constexpr GeneratorPeriod_Default = 100;
}

using GeneratorMode = int;
enum GeneratorMode_
{
    GeneratorMode_SquareSignal,
    GeneratorMode_SawtoothSignal,
    GeneratorMode_Count,
};

namespace Const
{
    std::vector<std::string> const GeneratorModeStrings = {"Square signal", "Sawtooth signal"};
}

//*******************
//* Depot constants *
//*******************
namespace Const
{
    auto constexpr DepotStorageLimit_Min = 0.0f;
    auto constexpr DepotStorageLimit_Max = 1000.0f;
    auto constexpr DepotStorageLimit_Default = 200.0f;
    auto constexpr DepotStoredUsableEnergy_Default = 0.0f;
}

//********************
//* Sensor constants *
//********************
namespace Channels
{
    auto constexpr SensorWithRelocationScan = 0;
    auto constexpr SensorFoundResult = 0;
    auto constexpr SensorAngle = 1;
    auto constexpr SensorMass = 2;  // numCells for SensorMode_DetectCreature and density for the other modes
    auto constexpr SensorDistance = 3;
}
namespace Const
{
    auto constexpr SensorRange_Min = 0;
    auto constexpr SensorRange_Max = 512;
    auto constexpr SensorMinRange_Default = 0;
    auto constexpr SensorMaxRange_Default = 255;
    auto constexpr SensorAutoTrigger_Default = true;
    auto constexpr SensorTagForAttackers_Default = true;
    auto constexpr DetectEnergyMinDensity_Min = 0.0f;
    auto constexpr DetectEnergyMinDensity_Max = 1.0f;
    auto constexpr DetectEnergyMinDensity_Default = 0.05f;
    auto constexpr DetectFreeCellMinDensity_Min = 0.0f;
    auto constexpr DetectFreeCellMinDensity_Max = 1.0f;
    auto constexpr DetectFreeCellMinDensity_Default = 0.05f;
    auto constexpr RestrictToColors_Min = 0;
    auto constexpr RestrictToColors_Max = (1 << MAX_COLORS) - 1;
    auto constexpr RestrictToColors_Default = (1 << MAX_COLORS) - 1;
    auto constexpr CreatureNumCells_Min = 0;
}

using LineageRestriction = int;
enum LineageRestriction_
{
    LineageRestriction_No,
    LineageRestriction_RelatedLineage,
    LineageRestriction_UnrelatedLineage,
    LineageRestriction_Count,
};

using SensorMode = int;
enum SensorMode_
{
    SensorMode_DetectEnergy,
    SensorMode_DetectSolid,
    SensorMode_DetectFreeCell,
    SensorMode_DetectCreature,
    SensorMode_Count,
};

namespace Const
{
    std::vector<std::string> const SensorModeStrings = {"Detect energy", "Detect solid", "Detect free cell", "Detect creature"};
}

//********************
//* Muscle constants *
//********************
namespace Channels
{
    auto constexpr MuscleAngle = 1;
}
namespace Const
{
    auto constexpr MuscleModeRatio_Min = 0.0f;
    auto constexpr MuscleModeRatio_Max = 1.0f;
    auto constexpr MuscleMaxAngleDeviation_Default = 0.2f;
    auto constexpr MuscleForwardBackwardRatio_Default = 0.8f;
    auto constexpr MuscleAttractionRepulsionRatio_Default = 0.8f;
    auto constexpr MuscleMaxDistanceDeviation_Default = 0.8f;
}

using MuscleMode = int;
enum MuscleMode_
{
    MuscleMode_AutoBending,
    MuscleMode_ManualBending,
    MuscleMode_AngleBending,
    MuscleMode_AutoCrawling,
    MuscleMode_ManualCrawling,
    MuscleMode_DirectMovement,
    MuscleMode_Count,
};

namespace Const
{
    std::vector<std::string> const MuscleModeStrings =
        {"Auto bending", "Manual bending", "Angle bending", "Auto crawling", "Manual crawling", "Direct movement"};
}

//**********************
//* Attacker constants *
//**********************
namespace Channels
{
    auto constexpr AttackerSuccess = 2;
}

using AttackerMode = int;
enum AttackerMode_
{
    AttackerMode_FreeCell,
    AttackerMode_Creature,
    AttackerMode_Count,
};

namespace Const
{
    std::vector<std::string> const AttackerModeStrings = {"Free cell", "Creature"};
}

//**********************
//* Defender constants *
//**********************
using DefenderMode = int;
enum DefenderMode_
{
    DefenderMode_DefendAgainstAttacker,
    DefenderMode_DefendAgainstInjector,
    DefenderMode_Count,
};

namespace Const
{
    std::vector<std::string> const DefenderModeStrings = {"Anti-attacker", "Anti-injector"};
}

//**********************
//* Injector constants *
//**********************
namespace Channels
{
    auto constexpr InjectorSuccess = 1;
}
namespace Const
{
    auto constexpr InjectorGeneIndex_Default = 0;
}

using InjectorMode = int;
enum InjectorMode_
{
    InjectorMode_InjectOnlyEmptyCells,
    InjectorMode_InjectAll,
    InjectorMode_Count,
};

namespace Const
{
    std::vector<std::string> const InjectorModeStrings = {"Only empty cells", "All cells"};
}

//***********************
//* Detonator constants *
//***********************
namespace Const
{
    auto constexpr DetonatorCountdown_Min = 1;
    auto constexpr DetonatorCountdown_Default = 10;
}

using DetonatorState = int;
enum DetonatorState_
{
    DetonatorState_Ready,
    DetonatorState_Activated,
    DetonatorState_Exploded,
};

//*************************
//* Reconnector constants *
//*************************
namespace Channels
{
    auto constexpr ReconnectorSuccess = 2;
}

using ReconnectorMode = int;
enum ReconnectorMode_
{
    ReconnectorMode_Solid,
    ReconnectorMode_FreeCell,
    ReconnectorMode_Creature,
    ReconnectorMode_Count,
};

namespace Const
{
    std::vector<std::string> const ReconnectorModeStrings = {"Solid", "Free cell", "Creature"};
}

//********************
//* Memory constants *
//********************
namespace Channels
{
    auto constexpr MemoryReadWriteAction = 0;
}
namespace Const
{
    auto constexpr DigestorRawEnergyConductivity_Min = 0.0f;
    auto constexpr DigestorRawEnergyConductivity_Max = 1.0f;
    auto constexpr DigestorRawEnergyConductivity_Default = 0.5f;
    auto constexpr MemoryChannelBitMask_Min = uint16_t{0};
    auto constexpr MemoryChannelBitMask_Max = uint16_t{0xffff};
    auto constexpr MemoryNumSignalEntries_Min = 0;
    auto constexpr MemoryNumSignalEntries_Max = MAX_CELL_MEMORY_ENTRIES;
    auto constexpr SignalDelay_Min = 0;
    auto constexpr SignalDelay_Max = MAX_CELL_MEMORY_ENTRIES;
    auto constexpr SignalDelay_Default = 10;
    auto constexpr SignalIntegratorNewSignalWeight_Min = 0.0f;
    auto constexpr SignalIntegratorNewSignalWeight_Max = 1.0f;
    auto constexpr SignalIntegratorNewSignalWeight_Default = 0.5f;
}

using MemoryMode = int;
enum MemoryMode_
{
    MemoryMode_SignalDelay,
    MemoryMode_SignalRecorder,
    MemoryMode_SignalStorage,
    MemoryMode_SignalIntegrator,
    MemoryMode_Count,
};

namespace Const
{
    std::vector<std::string> const MemoryModeStrings = {"Signal delay", "Signal recorder", "Signal storage", "Signal integrator"};
}

using SignalRecorderState = uint8_t;
enum SignalRecorderState_
{
    SignalRecorderState_Idle,
    SignalRecorderState_Recording,
    SignalRecorderState_Reading,
};

//***************************
//* Communicator constants *
//***************************
namespace Channels
{
    auto constexpr CommunicatorAngle = 1;
    auto constexpr CommunicatorDistance = 3;
}
namespace Const
{
    auto constexpr CommunicatorRange_Min = 0;
    auto constexpr CommunicatorRange_Max = 20;
    auto constexpr CommunicatorRange_Default = 15;
    auto constexpr CommunicatorOneway_Default = true;
    auto constexpr CommunicatorOnewayMinAngle = 100.0f;
}

using CommunicatorMode = int;
enum CommunicatorMode_
{
    CommunicatorMode_Sender,
    CommunicatorMode_Receiver,
    CommunicatorMode_Count,
};

namespace Const
{
    std::vector<std::string> const CommunicatorModeStrings = {"Send", "Receive"};
}

//****************************
//* Spawning point constants *
//****************************
using SpawningPointMode = int;
enum SpawningPointMode_
{
    SpawningPointMode_Fixed,
    SpawningPointMode_Collecting,
    SpawningPointMode_Count,
};

namespace Const
{
    std::vector<std::string> const SpawningPointModeStrings = {"Fixed", "Collecting"};

    auto constexpr SpawningPointInterval_Min = 1;
    auto constexpr SpawningPointInterval_Default = 2000;
    auto constexpr SpawningPointMaxNumGenomes_Min = 1;
    auto constexpr SpawningPointMaxNumGenomes_Default = 10;
    auto constexpr SpawningPointAutoTriggerInterval_Min = 1;
    auto constexpr SpawningPointAutoTriggerInterval_Default = 50;
    auto constexpr SpawningPointColor_Default = FloatColorRGB{0.55f, 1.0f, 0.65f};
    auto constexpr SpawningPointRadius_Min = 0.1f;
    auto constexpr SpawningPointRadius_Max = 10.0f;
    auto constexpr SpawningPointRadius_Default = 1.25f;
}
