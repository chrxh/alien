
add_library(EngineImpl
    BenchmarkKernelsService.cu
    BenchmarkKernelsService.cuh
    DataAccessKernelsService.cu
    DataAccessKernelsService.cuh
    Definitions.h
    DescConverterService.cpp
    DescConverterService.h
    EditKernelsService.cu
    EditKernelsService.cuh
    EngineWorker.cpp
    EngineWorker.h
    GarbageCollectorKernelsService.cu
    GarbageCollectorKernelsService.cuh
    GeometryKernelsService.cu
    GeometryKernelsService.cuh
    KernelCompilationHelper.cpp
    KernelCompilationHelper.h
    KernelLaunchSettingsService.cu
    KernelLaunchSettingsService.cuh
    PropagationHelper.cuh
    SelectionKernelsService.cu
    SelectionKernelsService.cuh
    SimulationCudaFacade.cu
    SimulationCudaFacade.cuh
    SimulationFacadeImpl.cpp
    SimulationFacadeImpl.h
    SimulationKernelsService.cu
    SimulationKernelsService.cuh
    SimulationParametersUpdateService.cu
    SimulationParametersUpdateService.cuh
    StatisticsKernelsService.cu
    StatisticsKernelsService.cuh
    StatisticsService.cu
    StatisticsService.cuh
    TestKernelsService.cu
    TestKernelsService.cuh)

target_link_libraries(EngineImpl Base)
target_link_libraries(EngineImpl EngineKernels)

target_link_libraries(EngineImpl Boost::boost)
target_include_directories(EngineImpl
    PRIVATE
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

target_link_libraries(EngineImpl cudart)

# See https://gitlab.kitware.com/cmake/cmake/-/issues/17520
set_property(TARGET EngineImpl PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)

if(USE_WEBGPU)
    alien_mark_webgpu_target(EngineImpl)
endif()

target_precompile_headers(EngineImpl PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:<algorithm$<ANGLE-R>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<memory$<ANGLE-R>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<string$<ANGLE-R>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<vector$<ANGLE-R>>"
    "$<$<COMPILE_LANGUAGE:CXX>:<cmath$<ANGLE-R>>"
)

if (MSVC)
    target_compile_options(EngineImpl PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/MP>)
endif()
