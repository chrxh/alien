#include <gtest/gtest.h>

#include <Data/NeuralNetWeight.h>

TEST(NeuralNetWeightTests, orderingUsesSignedQuantizedValue)
{
    EXPECT_LT(NeuralNetWeight(-1.5f), NeuralNetWeight(0.0f));
    EXPECT_LT(NeuralNetWeight(0.0f), NeuralNetWeight(1.5f));
    EXPECT_EQ(NeuralNetWeight(0.001f), NeuralNetWeight(0.0f));
    EXPECT_EQ(NeuralNetWeight(-100.0f), NeuralNetWeight(-4.0f));
    EXPECT_GT(NeuralNetWeight(100.0f), NeuralNetWeight(3.0f));
}
