#include <ranges>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <Base/Views.h>

TEST(ViewsTests, enumeratePreservesMutableReferences)
{
    std::vector<int> values{10, 20, 30};
    for (auto&& [index, value] : values | Views::enumerate)
    {
        value += static_cast<int>(index);
    }
    EXPECT_EQ((std::vector<int>{10, 21, 32}), values);
}

TEST(ViewsTests, enumeratePreservesConstReferences)
{
    std::vector<std::string> const values{"first", "second"};
    for (auto const& [index, value] : Views::enumerate(values))
    {
        EXPECT_EQ(&values.at(index), &value);
    }
}

TEST(ViewsTests, enumerateOwnsTemporaryRange)
{
    auto indexed = Views::enumerate(std::vector<int>{4, 5, 6});
    int sum = 0;
    for (auto const& [index, value] : indexed)
    {
        sum += static_cast<int>(index) + value;
    }
    EXPECT_EQ(18, sum);
}

TEST(ViewsTests, enumerateComposesWithDrop)
{
    std::vector<int> values{4, 5, 6};
    std::vector<int> indices;
    for (auto const& [index, value] : values | Views::enumerate | std::views::drop(1))
    {
        indices.push_back(static_cast<int>(index));
        EXPECT_EQ(values.at(index), value);
    }
    EXPECT_EQ((std::vector<int>{1, 2}), indices);
}

TEST(ViewsTests, enumerateEmptyRange)
{
    std::vector<int> values;
    EXPECT_TRUE(std::ranges::empty(Views::enumerate(values)));
}
