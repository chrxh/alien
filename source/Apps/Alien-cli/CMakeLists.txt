add_library(AlienCliCommon OBJECT
    CommandLineArguments.h
    CommandLineParser.cpp
    CommandLineParser.h
    ConsoleOutput.cpp
    ConsoleOutput.h
    Main.cpp
    PeriodicUploader.cpp
    PeriodicUploader.h
    ServerSession.cpp
    ServerSession.h
    SimulationRecorder.cpp
    SimulationRecorder.h
    SimulationRunner.cpp
    SimulationRunner.h)

target_link_libraries(AlienCliCommon PUBLIC
    Base
    ConsoleUi
    EngineFacade
    EngineInterface
    Data
    Network
    PersisterInterface
    PersisterImpl
    Boost::boost
    Boost::json
    GTest::GTest GTest::Main
    CLI11::CLI11)

target_precompile_headers(AlienCliCommon PRIVATE
    <memory>
    <string>
    <vector>)

if(MSVC)
    target_compile_options(AlienCliCommon PRIVATE "/MP")
endif()

if(TARGET alien-cli)
    target_link_libraries(alien-cli PRIVATE AlienCliCommon EngineImpl)
endif()
