#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Persister/Interface/JsonSerializationScope.h>

TEST(JsonPrimitiveTests, preservesShortestFloatDecimalValues)
{
    std::vector<std::pair<float, double>> values{
        {0.1f, 0.1}, {-0.1f, -0.1}, {1.0f, 1.0}, {1.0f / 3, 0.33333334},
        {std::numeric_limits<float>::max(), 3.4028235e38},
        {std::numeric_limits<float>::lowest(), -3.4028235e38},
        {std::numeric_limits<float>::denorm_min(), 1e-45}};
    for (auto const& [input, expected] : values)
    {
        auto json = cereal::toJsonValue(input);
        ASSERT_TRUE(json.is_double());
        EXPECT_DOUBLE_EQ(expected, json.as_double());
    }
}

TEST(JsonPrimitiveTests, preservesSignedZeroAndNonfiniteValues)
{
    EXPECT_TRUE(std::signbit(cereal::toJsonValue(-0.0f).as_double()));
    EXPECT_FALSE(std::signbit(cereal::toJsonValue(0.0f).as_double()));
    EXPECT_EQ(std::numeric_limits<double>::infinity(), cereal::toJsonValue(std::numeric_limits<float>::infinity()).as_double());
    EXPECT_EQ(-std::numeric_limits<double>::infinity(), cereal::toJsonValue(-std::numeric_limits<float>::infinity()).as_double());
    EXPECT_TRUE(std::isnan(cereal::toJsonValue(std::numeric_limits<float>::quiet_NaN()).as_double()));
}

TEST(JsonPrimitiveTests, roundTripsExtremeFloatValues)
{
    std::vector<float> values{
        std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::min(), std::numeric_limits<float>::denorm_min(), 0.1f, -1.0f / 3};
    for (auto input : values)
    {
        auto json = boost::json::parse(boost::json::serialize(cereal::toJsonValue(input)), {}, {.numbers = boost::json::number_precision::precise});
        float result = 0;
        cereal::fromJsonValue(json, result, "value");
        EXPECT_EQ(input, result);
    }
}
