# mcp-win: native desktop-automation tools exposed over MCP.
#
# The static library is linked into Lumina-Engine-server (--win-tools, POST /mcp)
# and into the standalone stdio server Lumina-Engine-winmcp.exe, so the embedded
# and out-of-process paths share one implementation.

set(TARGET mcp-win)

add_library(${TARGET} STATIC mcp-win.cpp math-engine.cpp)

if (MSVC)
    target_compile_options(${TARGET} PRIVATE /utf-8)
endif()

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC vendor::nlohmann ${CMAKE_THREAD_LIBS_INIT})

if (WIN32)
    target_compile_definitions(${TARGET} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
    target_link_libraries(${TARGET} PUBLIC user32 gdi32 gdiplus shell32 advapi32 ole32 psapi)
endif()

set(TARGET llama-winmcp)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE mcp-win)

if (WIN32)
    target_compile_definitions(${TARGET} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
endif()

if (LLAMA_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
