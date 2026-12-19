add_executable(test_toy_reader "${VELRI_FORMAT_DIR}/test_reader.c")
target_include_directories(test_toy_reader PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(test_toy_reader PRIVATE ${VELRI_FORMAT_TEST_ENGINE} VelriLib::velri)
velri_strict_target(test_toy_reader)
add_test(NAME toy_reader COMMAND test_toy_reader)

# End-to-end acceptance test for the test-only `toy` container format.
if(VELRI_LIB_BACKENDS AND "exl3" IN_LIST VELRI_DISCOVERED_FORMATS)
    add_executable(test_toy_format "${VELRI_FORMAT_DIR}/test_toy.c")
    target_include_directories(test_toy_format PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${VELRI_FORMAT_DIR}"
    )
    target_link_libraries(test_toy_format PRIVATE ${VELRI_FORMAT_TEST_ENGINE} VelriLib::velri)
    velri_strict_target(test_toy_format)
    add_test(NAME toy_format COMMAND test_toy_format)
endif()
