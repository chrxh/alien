target_sources(PersisterTests
PUBLIC
    ContentSnapshotTests.cpp
    GridSimulationGenerator.cpp
    JsonSerializationTests.cpp
    JsonPrimitiveTests.cpp
    LocalLibraryServiceTests.cpp
    SerializerServiceTest.cpp
    SerializationBufferTests.cpp
    Testsuite.cpp)

target_link_libraries(PersisterTests Base)
target_link_libraries(PersisterTests EngineKernels)
target_link_libraries(PersisterTests EngineImpl)
target_link_libraries(PersisterTests Data)
target_link_libraries(PersisterTests EngineInterface)
target_link_libraries(PersisterTests EngineTestData)
target_link_libraries(PersisterTests PersisterInterface)

target_include_directories(PersisterTests
    PRIVATE
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

target_link_libraries(PersisterTests cudart)
target_link_libraries(PersisterTests Boost::boost)
target_link_libraries(PersisterTests GTest::GTest GTest::Main)

target_precompile_headers(PersisterTests PRIVATE
    <memory>
    <string>
    <vector>
    <gtest/gtest.h>
)

if (MSVC)
    target_compile_options(PersisterTests PRIVATE "/MP")
endif()
