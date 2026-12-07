#include <gtest/gtest.h>

#include <Engine/Interface/StatisticsHistoryService.h>

namespace
{
    StatisticsEntry entry(uint32_t lineageId, uint64_t created)
    {
        StatisticsEntry result;
        LineageStatisticsEntry lineage;
        lineage.lineageId = lineageId;
        lineage.colorBitset = 1;
        lineage.numCreatures = 1;
        lineage.numCreatedCreatures = created;
        result.lineageEntries.push_back(lineage);
        return result;
    }
}

TEST(StatisticsHistoryServiceTests, instancesHaveIndependentSamplingState)
{
    StatisticsHistory first;
    StatisticsHistory second;
    StatisticsHistoryService firstService;
    StatisticsHistoryService secondService;
    firstService.addDataPoint(first, entry(1, 2), 100);
    secondService.addDataPoint(second, entry(2, 7), 10);
    auto data = second.getCopiedData();
    ASSERT_EQ(1, data.colors.size());
    EXPECT_EQ(10, data.colors.back().timestep);
    ASSERT_EQ(1, data.lineages.size());
    EXPECT_EQ(7, data.lineages.at(2).back().data.numCreatedCreatures);
    EXPECT_EQ(100, first.getCopiedData().colors.back().timestep);
}

TEST(StatisticsHistoryServiceTests, archivesExtinctLineageCounters)
{
    StatisticsHistory history;
    StatisticsHistoryService service;
    service.addDataPoint(history, entry(1, 2), 0);
    service.addDataPoint(history, entry(2, 3), 11);
    auto data = history.getCopiedData();
    EXPECT_FALSE(data.lineages.contains(1));
    EXPECT_TRUE(data.lineages.contains(2));
    ASSERT_EQ(2, data.colors.size());
    EXPECT_EQ(5, data.colors.back().data.at(1).numCreatedCreatures);
    EXPECT_EQ(1, data.colors.back().data.at(1).numCreatures);
}

TEST(StatisticsHistoryServiceTests, compressesHistoryAndResetsTime)
{
    StatisticsHistory history;
    StatisticsHistoryService service;
    for (uint64_t i = 0; i < 1100; ++i)
    {
        service.addDataPoint(history, entry(1, i), i * 11);
    }
    auto data = history.getCopiedData();
    EXPECT_LE(data.colors.size(), 1000);
    EXPECT_LE(data.lineages.at(1).size(), 1000);
    EXPECT_GT(data.colors.back().data.at(1).numCreatedCreatures, 1000);
    service.resetTime(history, 55);
    for (auto const& sample : history.getCopiedData().colors)
    {
        EXPECT_LT(sample.timestep, 55);
    }
}
