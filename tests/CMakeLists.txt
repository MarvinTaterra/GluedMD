find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Run collected tests through pytest, including module-level optional skips.
set(GLUED_TEST_RUNNER "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/run_ctest.py"
    --core "$<TARGET_FILE:OpenMMGlued>"
    --python-dir "${CMAKE_BINARY_DIR}/python"
    --python-dir "${CMAKE_SOURCE_DIR}/python")
foreach(platform Reference CUDA OpenCL)
    if(TARGET OpenMMGlued${platform})
        list(APPEND GLUED_TEST_RUNNER --plugin "$<TARGET_FILE:OpenMMGlued${platform}>")
    endif()
endforeach()

add_test(NAME pytest_suite COMMAND ${GLUED_TEST_RUNNER})
set_tests_properties(pytest_suite PROPERTIES TIMEOUT 900)

# A script, not a pytest module: every platform including the Reference stub.
add_test(NAME test_api_smoke COMMAND ${GLUED_TEST_RUNNER}
    --script "${CMAKE_CURRENT_SOURCE_DIR}/test_api_smoke.py")
set_tests_properties(test_api_smoke PROPERTIES TIMEOUT 300)
