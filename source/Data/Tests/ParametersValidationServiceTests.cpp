#include <gtest/gtest.h>

#include <Data/ParametersValidationService.h>

class ParametersValidationServiceTests : public ::testing::Test
{
protected:
    void validateAndCorrect(SimulationParameters& parameters) const
    {
        ParametersValidationService::get().validateAndCorrect({.worldSize = {1000, 1000}}, parameters);
    }
};

TEST_F(ParametersValidationServiceTests, digestionRules_keepsValidRule)
{
    SimulationParameters parameters;
    auto& digestionRules = parameters.digestionRules.value;
    digestionRules.numRules = 1;
    digestionRules.rules[0] = {
        .digestorColor = 1, .inputColor1 = 0, .inputColor2 = {.value = 3, .enabled = true}, .inputShare1 = 0.6f, .efficiency = 0.7f, .byproductColor = 2};
    auto expectedDigestionRules = digestionRules;

    validateAndCorrect(parameters);

    EXPECT_EQ(expectedDigestionRules, digestionRules);
}

TEST_F(ParametersValidationServiceTests, digestionRules_correctsInvalidRule)
{
    SimulationParameters parameters;
    auto& digestionRules = parameters.digestionRules.value;
    digestionRules.numRules = MAX_DIGESTION_RULES + 5;
    auto& rule = digestionRules.rules[0];
    rule = {.digestorColor = MAX_COLORS + 3, .inputColor1 = -1, .inputShare1 = 1.5f, .efficiency = -0.5f, .byproductColor = MAX_COLORS};

    validateAndCorrect(parameters);

    EXPECT_EQ(MAX_DIGESTION_RULES, digestionRules.numRules);
    EXPECT_EQ(MAX_COLORS - 1, rule.digestorColor);
    EXPECT_EQ(0, rule.inputColor1);
    EXPECT_EQ(1.0f, rule.inputShare1);
    EXPECT_EQ(0.0f, rule.efficiency);
    EXPECT_EQ(MAX_COLORS - 1, rule.byproductColor);
}

TEST_F(ParametersValidationServiceTests, digestionRules_separatesEqualInputColors)
{
    SimulationParameters parameters;
    auto& digestionRules = parameters.digestionRules.value;
    digestionRules.numRules = 2;
    digestionRules.rules[0] = {.digestorColor = 0, .inputColor1 = 4, .inputColor2 = {.value = 4, .enabled = true}};
    digestionRules.rules[1] = {.digestorColor = 0, .inputColor1 = MAX_COLORS - 1, .inputColor2 = {.value = MAX_COLORS - 1, .enabled = true}};

    validateAndCorrect(parameters);

    EXPECT_EQ(5, digestionRules.rules[0].inputColor2.value);
    EXPECT_EQ(0, digestionRules.rules[1].inputColor2.value);
}
