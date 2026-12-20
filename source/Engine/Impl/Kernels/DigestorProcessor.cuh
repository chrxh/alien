#pragma once

#include <Data/CellTypeConstants.h>

#include "ConstantMemory.cuh"
#include "EntityFactory.cuh"
#include "ObjectConnectionProcessor.cuh"
#include "ParameterCalculator.cuh"
#include "RawEnergyHelper.cuh"
#include "SimulationData.cuh"
#include "SimulationStatistics.cuh"

class DigestorProcessor
{
public:
    __inline__ __device__ static void process(SimulationData& data, SimulationStatistics& result);

private:
    __inline__ __device__ static void processCell(SimulationData& data, SimulationStatistics& statistics, Object* object);

    __inline__ __device__ static void digest(SimulationData& data, Object* object);
    __inline__ __device__ static void digestWithoutRules(Cell& cell, float maxConvertedEnergy);
    __inline__ __device__ static void digestByRule(SimulationData& data, Cell& cell, DigestionRule const& rule, float maxConvertedEnergy);
    __inline__ __device__ static float getConvertibleEnergy(Cell const& cell, DigestionRule const& rule);
    __inline__ __device__ static void addByproduct(SimulationData& data, Digestor& digestor, int color, float energy);

    __inline__ __device__ static void releaseByproduct(SimulationData& data, Object* object);
    __inline__ __device__ static void releaseByproductThroughLargestGap(SimulationData& data, Object* object);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__device__ __inline__ void DigestorProcessor::process(SimulationData& data, SimulationStatistics& result)
{
    auto& operations = data.cellTypeOperations[CellType_Digestor];
    auto partition = calcSystemThreadPartition(operations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        processCell(data, result, operations.at(i).object);
    }
}

__device__ __inline__ void DigestorProcessor::processCell(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    digest(data, object);
    releaseByproduct(data, object);
}

__inline__ __device__ void DigestorProcessor::digest(SimulationData& data, Object* object)
{
    auto& cell = object->typeData.cell;
    auto maxConvertedEnergy = (1.0f - cell.cellTypeData.digestor.rawEnergyConductivity) * cudaSimulationParameters.maxRawEnergyConversion.value[object->color]
        * TIMESTEPS_PER_CELL_FUNCTION;

    auto const& digestionRules = cudaSimulationParameters.digestionRules.value;
    auto existsRuleForDigestor = false;
    int applicableRules[MAX_DIGESTION_RULES];
    auto numApplicableRules = 0;
    for (int i = 0; i < digestionRules.numRules; ++i) {
        auto const& rule = digestionRules.rules[i];
        if (rule.digestorColor != object->color) {
            continue;
        }
        existsRuleForDigestor = true;
        if (getConvertibleEnergy(cell, rule) > NEAR_ZERO) {
            applicableRules[numApplicableRules] = i;
            ++numApplicableRules;
        }
    }

    if (!existsRuleForDigestor) {
        digestWithoutRules(cell, maxConvertedEnergy);
    } else if (numApplicableRules > 0) {
        auto selection = numApplicableRules > 1 ? data.primaryNumberGen.random(numApplicableRules - 1) : 0;
        digestByRule(data, cell, digestionRules.rules[applicableRules[selection]], maxConvertedEnergy);
    }
}

__inline__ __device__ void DigestorProcessor::digestWithoutRules(Cell& cell, float maxConvertedEnergy)
{
    auto convertedEnergy = min(cell.getRawEnergy(), maxConvertedEnergy);
    RawEnergyHelper::removeFromAllColors(cell, convertedEnergy);
    cell.usableEnergy += convertedEnergy;
}

__inline__ __device__ void DigestorProcessor::digestByRule(SimulationData& data, Cell& cell, DigestionRule const& rule, float maxConvertedEnergy)
{
    auto convertedEnergy = min(getConvertibleEnergy(cell, rule), maxConvertedEnergy);
    RawEnergyHelper::remove(cell, rule.inputColor1, convertedEnergy * rule.getInputShare1());
    RawEnergyHelper::remove(cell, rule.inputColor2.value, convertedEnergy * rule.getInputShare2());

    auto byproductEnergy = convertedEnergy * (1.0f - rule.efficiency);
    cell.usableEnergy += convertedEnergy - byproductEnergy;
    if (byproductEnergy > 0) {
        addByproduct(data, cell.cellTypeData.digestor, calcMod(rule.byproductColor, MAX_COLORS), byproductEnergy);
    }
}

__inline__ __device__ float DigestorProcessor::getConvertibleEnergy(Cell const& cell, DigestionRule const& rule)
{
    auto result = Infinity<float>::value;
    if (rule.getInputShare1() > 0) {
        result = min(result, cell.rawEnergies[calcMod(rule.inputColor1, MAX_COLORS)] / rule.getInputShare1());
    }
    if (rule.getInputShare2() > 0) {
        result = min(result, cell.rawEnergies[calcMod(rule.inputColor2.value, MAX_COLORS)] / rule.getInputShare2());
    }
    return result;
}

__inline__ __device__ void DigestorProcessor::addByproduct(SimulationData& data, Digestor& digestor, int color, float energy)
{
    digestor.byproductEnergy += energy;
    if (digestor.byproductColor != color) {
        auto shareOfNewColor = energy / digestor.byproductEnergy;
        if (data.primaryNumberGen.random() <= shareOfNewColor) {
            digestor.byproductColor = color;
        }
    }
}

__inline__ __device__ void DigestorProcessor::releaseByproduct(SimulationData& data, Object* object)
{
    auto& digestor = object->typeData.cell.cellTypeData.digestor;
    if (digestor.byproductEnergy < NEAR_ZERO || digestor.byproductEnergy < cudaSimulationParameters.minByproductEnergy.value[object->color]) {
        return;
    }
    auto minFreeCellEnergy = ParameterCalculator::calcParameter(cudaSimulationParameters.minCellEnergy, data, object->pos, digestor.byproductColor);
    if (digestor.byproductEnergy < minFreeCellEnergy) {
        return;
    }
    auto retentionProbabilityPerTimestep = 1.0f - cudaSimulationParameters.byproductReleaseProbability.value[object->color];
    auto releaseProbability = 1.0f - powf(retentionProbabilityPerTimestep, toFloat(TIMESTEPS_PER_CELL_FUNCTION));
    if (data.primaryNumberGen.random() >= releaseProbability) {
        return;
    }
    releaseByproductThroughLargestGap(data, object);
}

__inline__ __device__ void DigestorProcessor::releaseByproductThroughLargestGap(SimulationData& data, Object* object)
{
    auto constexpr CrossingCheckRadius = 3.0f;

    auto angle = ObjectConnectionProcessor::calcLargestGapReferenceAndActualAngle(data, object, 0.0f).actualAngle;
    auto releasePos = object->pos + Math::unitVectorOfAngle(angle) * (cudaSimulationParameters.smoothingLength.value * Const::SeparatedCellDistance);
    if (ObjectConnectionProcessor::existCrossingConnectionsWithoutLocking(data, object->pos, releasePos, CrossingCheckRadius, object->detached())) {
        return;
    }
    data.world.correctPosition(releasePos);

    auto& digestor = object->typeData.cell.cellTypeData.digestor;
    EntityFactory factory;
    factory.init(&data);
    auto freeCell = factory.createFreeCell(digestor.byproductEnergy, releasePos, object->vel);
    freeCell->color = digestor.byproductColor;
    digestor.byproductEnergy = 0.0f;
}
