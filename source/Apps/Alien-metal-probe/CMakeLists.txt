add_executable(alien-metal-probe Main.cpp)
target_link_libraries(alien-metal-probe PRIVATE EngineMetal)
target_compile_options(alien-metal-probe PRIVATE -Wall -Wextra -Werror)
set_target_properties(alien-metal-probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
