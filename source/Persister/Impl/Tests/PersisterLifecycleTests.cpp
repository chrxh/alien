#include <gtest/gtest.h>

#include <Persister/Impl/PersisterFacadeImpl.h>

TEST(PersisterLifecycleTests, handlesShutdownBeforeSetup)
{
    _PersisterFacadeImpl facade;
    facade.shutdown();
    facade.shutdown();
}

TEST(PersisterLifecycleTests, handlesRepeatedShutdownAndRestartAfterJoiningWorkers)
{
    _PersisterFacadeImpl facade;
    facade.setup();
    facade.shutdown();
    facade.shutdown();
    facade.restart();
    facade.shutdown();
}
