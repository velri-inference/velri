add_library(velri_oai STATIC
    oai_net.c
    oai_json.c
    oai_jinja.c
    oai_jinja_casemap.c
    oai_chat.c
    oai_server.c
)
add_library(Velri::oai ALIAS velri_oai)

target_include_directories(velri_oai
    PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(velri_oai PUBLIC velri_engine)
if(WIN32)
    target_link_libraries(velri_oai PRIVATE ws2_32)
else()
    target_link_libraries(velri_oai PRIVATE Threads::Threads)
endif()
velri_strict_target(velri_oai)
