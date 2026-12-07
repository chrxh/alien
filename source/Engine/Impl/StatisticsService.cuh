#pragma once

#include <Base/Singleton.h>
#include <Engine/Interface/StatisticsHistoryService.h>

class StatisticsService : public StatisticsHistoryService
{
    MAKE_SINGLETON(StatisticsService);
};
