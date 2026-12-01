add_executable(velri_cli
    ui.c
    main.c
)
set_target_properties(velri_cli PROPERTIES
    OUTPUT_NAME velri
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_include_directories(velri_cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(velri_cli PRIVATE velri_oai velri_engine)
if(NOT WIN32)
    target_link_libraries(velri_cli PRIVATE Threads::Threads)
endif()
velri_apply_warnings(velri_cli)
