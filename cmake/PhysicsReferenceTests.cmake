function(alienAddPhysicsReferenceTests captureTarget backend)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(captureFile "${PROJECT_BINARY_DIR}/${backend}PhysicsReference.json")
    add_test(NAME ${backend}ReferenceCapture COMMAND ${captureTarget} "${captureFile}")
    set_tests_properties(${backend}ReferenceCapture PROPERTIES FIXTURES_SETUP ${backend}PhysicsReference)
    add_test(NAME ${backend}ReferenceComparison COMMAND "${Python3_EXECUTABLE}" -B
        "${PROJECT_SOURCE_DIR}/tools/compare_physics_references.py"
        "${PROJECT_SOURCE_DIR}/source/Engine/Interface/TestData/CudaPhysicsReference.json.gz"
        "${captureFile}"
        --report "${PROJECT_BINARY_DIR}/${backend}PhysicsComparison.json")
    set_tests_properties(${backend}ReferenceComparison PROPERTIES FIXTURES_REQUIRED ${backend}PhysicsReference)
    if(NOT TEST PhysicsReferenceComparatorTests)
        add_test(NAME PhysicsReferenceComparatorTests COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover
            -s "${PROJECT_SOURCE_DIR}/tools/tests" -v)
    endif()
endfunction()
