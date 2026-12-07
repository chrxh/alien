target_sources(BaseTests
PUBLIC
    CallstackTests.cpp
    DocumentationReaderTests.cpp
    MarkdownParserTests.cpp
    StringHelperTests.cpp
    ViewsTests.cpp
    Testsuite.cpp)

target_link_libraries(BaseTests Base)

target_link_libraries(BaseTests GTest::GTest GTest::Main)

target_precompile_headers(BaseTests PRIVATE
    <string>
    <vector>
    <gtest/gtest.h>
)

if (MSVC)
    target_compile_options(BaseTests PRIVATE "/MP")
endif()
