# EXL3 format plugin unit, parity & end-to-end tests.
# Auto-included by root CMakeLists.txt when BUILD_TESTING=ON.

add_executable(test_exl3 "${VELRI_FORMAT_DIR}/test_exl3.c")
target_include_directories(test_exl3 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${velri_generated_include_dir}"
)
target_link_libraries(test_exl3 PRIVATE ${VELRI_FORMAT_TEST_ENGINE} VelriLib::velri)
if(UNIX)
    target_link_libraries(test_exl3 PRIVATE m)
endif()
velri_strict_target(test_exl3)
add_test(NAME exl3_format COMMAND test_exl3)
velri_watch_test_allocations(test_exl3)
