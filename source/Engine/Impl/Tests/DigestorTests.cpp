#include <algorithm>
#include <iterator>
#include <ranges>
#include <vector>

#include <gtest/gtest.h>

#include <Base/Math.h>

#include <Data/DescEditService.h>
#include <Data/Descs.h>
#include <Data/GenomeDesc.h>

#include <Engine/Interface/SimulationFacade.h>

#include "IntegrationTestFramework.h"

class DigestorTests : public IntegrationTestFramework
{
public:
    DigestorTests()
        : IntegrationTestFramework()
    {
        _parameters.innerFriction.value = 0;
        _parameters.friction.baseValue = 0;
        for (int i = 0; i < MAX_COLORS; ++i) {
            _parameters.radiationType1_strength.baseValue[i] = 0;
        }
        _simulationFacade->setSimulationParameters(_parameters);
    }

    ~DigestorTests() = default;
};

TEST_F(DigestorTests, conversion_noEnergyConversion)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc().setRawEnergyConversionRate(0.0f)).rawEnergy(100.0f)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();

    auto origDigestor = data.getObjectRef(0);
    auto actualDigestor = actualData.getObjectRef(0);

    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(approxCompare(actualDigestor.getCellRef().getRawEnergy(), origDigestor.getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(actualDigestor.getCellRef()._usableEnergy, origDigestor.getCellRef()._usableEnergy));
}

TEST_F(DigestorTests, conversion_allColorsWithoutRules)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc()
            .id(0)
            .pos({100.0f, 100.0f})
            .type(CellDesc().cellType(DigestorDesc().setRawEnergyConversionRate(1.0f)).rawEnergy(30.0f, 1).rawEnergy(10.0f, 2)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();

    auto actualDigestor = actualData.getObjectRef(0).getCellRef();
    auto convertedEnergy = _parameters.maxRawEnergyConversion.value[0] * TIMESTEPS_PER_CELL_FUNCTION;
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(approxCompare(30.0f - convertedEnergy * 0.75f, actualDigestor._rawEnergies.at(1)));
    EXPECT_TRUE(approxCompare(10.0f - convertedEnergy * 0.25f, actualDigestor._rawEnergies.at(2)));
    EXPECT_TRUE(approxCompare(100.0f + convertedEnergy, actualDigestor._usableEnergy));
}

TEST_F(DigestorTests, conversion_highEnergyConversionRate)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc().setRawEnergyConversionRate(1.0f)).rawEnergy(100.0f)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();

    auto origDigestor = data.getObjectRef(0);
    auto actualDigestor = actualData.getObjectRef(0);

    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(actualDigestor.getCellRef().getRawEnergy() < origDigestor.getCellRef().getRawEnergy() - NEAR_ZERO);
    EXPECT_TRUE(actualDigestor.getCellRef()._usableEnergy > origDigestor.getCellRef()._usableEnergy + NEAR_ZERO);
}

class DigestionRuleTests : public DigestorTests
{
public:
    DigestionRuleTests()
    {
        _parameters.maxRawEnergyConversion.value = ColorVector<float>::uniform(MaxRawEnergyConversion);
        _parameters.byproductReleaseProbability.value = ColorVector<float>::uniform(1.0f);
        _simulationFacade->setSimulationParameters(_parameters);
    }

    ~DigestionRuleTests() = default;

protected:
    static auto constexpr MaxRawEnergyConversion = 1.0f;
    static auto constexpr ConvertedEnergy = MaxRawEnergyConversion * TIMESTEPS_PER_CELL_FUNCTION;
    static auto constexpr ReleasableByproductEnergy = 60.0f;

    void setDigestionRules(std::vector<DigestionRule> const& rules)
    {
        auto& digestionRules = _parameters.digestionRules.value;
        digestionRules = DigestionRules();
        for (auto const& rule : rules) {
            digestionRules.rules[digestionRules.numRules] = rule;
            ++digestionRules.numRules;
        }
        _simulationFacade->setSimulationParameters(_parameters);
    }

    CellDesc createDigestor() const { return CellDesc().cellType(DigestorDesc().setRawEnergyConversionRate(1.0f)); }

    CellDesc createDigestorWithByproduct(float byproductEnergy, int byproductColor) const
    {
        return CellDesc().cellType(DigestorDesc().byproductEnergy(byproductEnergy).byproductColor(byproductColor));
    }

    DigestorDesc getDigestor(ContentDesc const& data, uint64_t id) const { return std::get<DigestorDesc>(data.getObjectRef(id).getCellRef()._cellType); }

    std::vector<ObjectDesc> getFreeCells(ContentDesc const& data) const
    {
        std::vector<ObjectDesc> result;
        std::ranges::copy_if(data._objects, std::back_inserter(result), [](auto const& object) { return object.getObjectType() == ObjectType_FreeCell; });
        return result;
    }
};

TEST_F(DigestionRuleTests, convertsOnlyInputColor)
{
    setDigestionRules({DigestionRule{.digestorColor = 0, .inputColor1 = 1}});
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestor().rawEnergy(30.0f, 1).rawEnergy(10.0f, 2)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    auto actualDigestor = actualData.getObjectRef(0).getCellRef();
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(approxCompare(30.0f - ConvertedEnergy, actualDigestor._rawEnergies.at(1)));
    EXPECT_TRUE(approxCompare(10.0f, actualDigestor._rawEnergies.at(2)));
    EXPECT_TRUE(approxCompare(100.0f + ConvertedEnergy, actualDigestor._usableEnergy));
}

TEST_F(DigestionRuleTests, convertsNothingWithoutInput)
{
    setDigestionRules({DigestionRule{.digestorColor = 0, .inputColor1 = 1}});
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestor().rawEnergy(10.0f, 2)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    auto actualDigestor = actualData.getObjectRef(0).getCellRef();
    EXPECT_TRUE(approxCompare(10.0f, actualDigestor._rawEnergies.at(2)));
    EXPECT_TRUE(approxCompare(100.0f, actualDigestor._usableEnergy));
}

TEST_F(DigestionRuleTests, digestorOfColorWithoutRuleConvertsAllColors)
{
    setDigestionRules({DigestionRule{.digestorColor = 3, .inputColor1 = 1}});
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestor().rawEnergy(10.0f, 2)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    auto actualDigestor = actualData.getObjectRef(0).getCellRef();
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(approxCompare(10.0f - ConvertedEnergy, actualDigestor._rawEnergies.at(2)));
    EXPECT_TRUE(approxCompare(100.0f + ConvertedEnergy, actualDigestor._usableEnergy));
}

TEST_F(DigestionRuleTests, twoInputs)
{
    setDigestionRules({DigestionRule{.digestorColor = 0, .inputColor1 = 0, .inputColor2 = {.value = 1, .enabled = true}, .inputShare1 = 0.6f}});
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestor().rawEnergy(30.0f, 0).rawEnergy(30.0f, 1)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    auto actualDigestor = actualData.getObjectRef(0).getCellRef();
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(approxCompare(30.0f - ConvertedEnergy * 0.6f, actualDigestor._rawEnergies.at(0)));
    EXPECT_TRUE(approxCompare(30.0f - ConvertedEnergy * 0.4f, actualDigestor._rawEnergies.at(1)));
    EXPECT_TRUE(approxCompare(100.0f + ConvertedEnergy, actualDigestor._usableEnergy));
}

TEST_F(DigestionRuleTests, twoInputs_limitedByScarceInput)
{
    setDigestionRules({DigestionRule{.digestorColor = 0, .inputColor1 = 0, .inputColor2 = {.value = 1, .enabled = true}, .inputShare1 = 0.6f}});
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestor().rawEnergy(30.0f, 0).rawEnergy(1.0f, 1)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    auto actualDigestor = actualData.getObjectRef(0).getCellRef();
    auto convertedEnergy = 1.0f / 0.4f;
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(approxCompare(30.0f - convertedEnergy * 0.6f, actualDigestor._rawEnergies.at(0)));
    EXPECT_TRUE(approxCompare(0.0f, actualDigestor._rawEnergies.at(1)));
    EXPECT_TRUE(approxCompare(100.0f + convertedEnergy, actualDigestor._usableEnergy));
}

TEST_F(DigestionRuleTests, twoInputs_convertsNothingWithoutSecondInput)
{
    setDigestionRules({DigestionRule{.digestorColor = 0, .inputColor1 = 0, .inputColor2 = {.value = 1, .enabled = true}, .inputShare1 = 0.6f}});
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestor().rawEnergy(30.0f, 0)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    auto actualDigestor = actualData.getObjectRef(0).getCellRef();
    EXPECT_TRUE(approxCompare(30.0f, actualDigestor._rawEnergies.at(0)));
    EXPECT_TRUE(approxCompare(100.0f, actualDigestor._usableEnergy));
}

TEST_F(DigestionRuleTests, efficiencyBelowOneLeavesByproduct)
{
    setDigestionRules({DigestionRule{.digestorColor = 0, .inputColor1 = 1, .efficiency = 0.7f, .byproductColor = 2}});
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestor().rawEnergy(30.0f, 1)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    auto actualDigestor = actualData.getObjectRef(0).getCellRef();
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(approxCompare(30.0f - ConvertedEnergy, actualDigestor._rawEnergies.at(1)));
    EXPECT_TRUE(approxCompare(100.0f + ConvertedEnergy * 0.7f, actualDigestor._usableEnergy));
    EXPECT_TRUE(approxCompare(ConvertedEnergy * 0.3f, getDigestor(actualData, 0)._byproductEnergy));
    EXPECT_EQ(2, getDigestor(actualData, 0)._byproductColor);
    EXPECT_TRUE(getFreeCells(actualData).empty());
}

TEST_F(DigestionRuleTests, randomChoiceAmongApplicableRules)
{
    auto constexpr NumDigestors = 40;

    setDigestionRules({DigestionRule{.digestorColor = 0, .inputColor1 = 1}, DigestionRule{.digestorColor = 0, .inputColor1 = 2}});
    ContentDesc data;
    for (auto index : std::views::iota(0, NumDigestors)) {
        data.addCreature(
            {ObjectDesc().id(index).pos({100.0f + toFloat(index) * 10.0f, 100.0f}).type(createDigestor().rawEnergy(30.0f, 1).rawEnergy(30.0f, 2))},
            CreatureDesc().id(1000 + index));
    }

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    auto numDigestorsWithFirstRule = 0;
    auto numDigestorsWithSecondRule = 0;
    for (auto const& object : actualData._objects) {
        auto const& rawEnergies = object.getCellRef()._rawEnergies;
        if (approxCompare(30.0f - ConvertedEnergy, rawEnergies.at(1)) && approxCompare(30.0f, rawEnergies.at(2))) {
            ++numDigestorsWithFirstRule;
        }
        if (approxCompare(30.0f, rawEnergies.at(1)) && approxCompare(30.0f - ConvertedEnergy, rawEnergies.at(2))) {
            ++numDigestorsWithSecondRule;
        }
    }
    EXPECT_LT(0, numDigestorsWithFirstRule);
    EXPECT_LT(0, numDigestorsWithSecondRule);
    EXPECT_EQ(NumDigestors, numDigestorsWithFirstRule + numDigestorsWithSecondRule);
}

TEST_F(DigestionRuleTests, byproductReleasedAsFreeCell)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestorWithByproduct(ReleasableByproductEnergy, 2)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    auto freeCells = getFreeCells(actualData);
    ASSERT_EQ(1, freeCells.size());
    auto freeCell = freeCells.front();
    auto distanceToDigestor = Math::length(freeCell._pos - actualData.getObjectRef(0)._pos);
    EXPECT_EQ(2, freeCell._color);
    EXPECT_TRUE(approxCompare(ReleasableByproductEnergy, freeCell.getFreeCellRef()._energy));
    EXPECT_TRUE(approxCompare(0.0f, getDigestor(actualData, 0)._byproductEnergy));
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_LT(1.0f, distanceToDigestor);
    EXPECT_LT(distanceToDigestor, 3.0f);
}

TEST_F(DigestionRuleTests, byproductReleasedThroughLargestGap)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestorWithByproduct(ReleasableByproductEnergy, 2)),
        ObjectDesc().id(1).pos({99.0f, 100.0f}),
        ObjectDesc().id(2).pos({100.0f, 99.0f}),
    });
    data.addConnection(0, 1);
    data.addConnection(0, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION * 2);

    auto actualData = _simulationFacade->getSimulationData();
    auto freeCells = getFreeCells(actualData);
    ASSERT_EQ(1, freeCells.size());
    auto deltaToDigestor = freeCells.front()._pos - actualData.getObjectRef(0)._pos;
    EXPECT_LT(0.5f, deltaToDigestor.x);
    EXPECT_LT(0.5f, deltaToDigestor.y);
}

TEST_F(DigestionRuleTests, byproductKeptBelowMinimumEnergy)
{
    auto byproductEnergy = _parameters.minByproductEnergy.value[0] - 10.0f;
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestorWithByproduct(byproductEnergy, 2)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION * 2);

    auto actualData = _simulationFacade->getSimulationData();
    EXPECT_TRUE(getFreeCells(actualData).empty());
    EXPECT_TRUE(approxCompare(byproductEnergy, getDigestor(actualData, 0)._byproductEnergy));
}

TEST_F(DigestionRuleTests, byproductKeptBelowMinimumEnergyOfFreeCell)
{
    auto byproductColor = 2;
    auto digestorColor = 1;
    _parameters.minCellEnergy.baseValue[byproductColor] = ReleasableByproductEnergy + 20.0f;
    _parameters.minCellEnergy.baseValue[digestorColor] = 10.0f;
    _simulationFacade->setSimulationParameters(_parameters);

    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).color(digestorColor).type(createDigestorWithByproduct(ReleasableByproductEnergy, byproductColor)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION * 2);

    auto actualData = _simulationFacade->getSimulationData();
    EXPECT_TRUE(getFreeCells(actualData).empty());
    EXPECT_TRUE(approxCompare(ReleasableByproductEnergy, getDigestor(actualData, 0)._byproductEnergy));
}

TEST_F(DigestionRuleTests, byproductReleasedAtMinimumEnergyOfFreeCell)
{
    auto byproductColor = 2;
    auto digestorColor = 1;
    _parameters.minCellEnergy.baseValue[byproductColor] = ReleasableByproductEnergy - 20.0f;
    _parameters.minCellEnergy.baseValue[digestorColor] = ReleasableByproductEnergy + 20.0f;
    _simulationFacade->setSimulationParameters(_parameters);

    auto data = ContentDesc().addCreature({
        ObjectDesc()
            .id(0)
            .pos({100.0f, 100.0f})
            .color(digestorColor)
            .type(createDigestorWithByproduct(ReleasableByproductEnergy, byproductColor).usableEnergy(200.0f)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    EXPECT_EQ(1, getFreeCells(actualData).size());
    EXPECT_TRUE(approxCompare(0.0f, getDigestor(actualData, 0)._byproductEnergy));
}

TEST_F(DigestionRuleTests, byproductKeptIfWayIsBlocked)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestorWithByproduct(ReleasableByproductEnergy, 2)),
        ObjectDesc().id(1).pos({101.0f, 100.0f}),
        ObjectDesc().id(2).pos({99.5f, 100.866f}),
        ObjectDesc().id(3).pos({99.5f, 99.134f}),
    });
    data.addConnection(0, 1);
    data.addConnection(0, 2);
    data.addConnection(0, 3);
    data.addConnection(1, 2);
    data.addConnection(2, 3);
    data.addConnection(3, 1);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION * 2);

    auto actualData = _simulationFacade->getSimulationData();
    EXPECT_TRUE(getFreeCells(actualData).empty());
    EXPECT_TRUE(approxCompare(ReleasableByproductEnergy, getDigestor(actualData, 0)._byproductEnergy));
}

TEST_F(DigestionRuleTests, byproductKeptIfWayIsBlockedByReleasingDigestors)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(createDigestorWithByproduct(ReleasableByproductEnergy, 2)),
        ObjectDesc().id(1).pos({101.0f, 100.0f}).type(createDigestorWithByproduct(ReleasableByproductEnergy, 2)),
        ObjectDesc().id(2).pos({99.5f, 100.866f}).type(createDigestorWithByproduct(ReleasableByproductEnergy, 2)),
        ObjectDesc().id(3).pos({99.5f, 99.134f}).type(createDigestorWithByproduct(ReleasableByproductEnergy, 2)),
    });
    data.addConnection(0, 1);
    data.addConnection(0, 2);
    data.addConnection(0, 3);
    data.addConnection(1, 2);
    data.addConnection(2, 3);
    data.addConnection(3, 1);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();
    EXPECT_EQ(3, getFreeCells(actualData).size());
    EXPECT_TRUE(approxCompare(ReleasableByproductEnergy, getDigestor(actualData, 0)._byproductEnergy));
    for (auto enclosingDigestorId : {1, 2, 3}) {
        EXPECT_TRUE(approxCompare(0.0f, getDigestor(actualData, enclosingDigestorId)._byproductEnergy));
    }
}
