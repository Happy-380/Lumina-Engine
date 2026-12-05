#pragma once

// mcp-win: Lumina-Engine's native (C++) desktop-automation toolset exposed over
// the Model Context Protocol, plus the embedded in-process registration used by
// Lumina-Engine-server (--win-tools) and its POST /mcp endpoint.
//
// Design notes (Build 37):
//   - no external process, no Python, no dependency on the upstream Windows-MCP
//     server design: every tool is implemented here with Win32/GDI+ (POSIX
//     subset for shell/files/system info on macOS/Linux)
//   - the same dispatch is used by the standalone stdio server
//     (Lumina-Engine-winmcp.exe), by the server's embedded tools and by the
//     server's HTTP MCP endpoint, so all three can never drift apart
//   - dangerous operations (power state, system settings, registry, service or
//     account changes, writes under the Windows directory) are refused unless
//     the caller explicitly opts in with allow_dangerous

#include <string>
#include <vector>

namespace mcp_win {

struct options {
    // allow power-state / system-settings / registry / service / account changes
    bool allow_dangerous = false;
    // allow synthetic mouse + keyboard input (screenshots and window queries stay enabled)
    bool allow_input = true;
    // do not actually inject input or touch the clipboard; report what would happen
    bool dry_run = false;
    // downscale screenshots so a capture stays cheap to ship to a model
    int max_screenshot_width = 1280;
    // where screenshots are written; empty => <temp>/lumina-winmcp
    std::string screenshot_dir;
    // append one line per tool call; empty => no log
    std::string log_file;
    // prefix added to every advertised tool name (the embedded server uses
    // "win_" so POST /mcp and GET /tools expose exactly the same names, which
    // lets clients dedupe them; the standalone binary leaves it empty)
    std::string tool_prefix;
};

// process-wide configuration, read by every tool call
void configure(const options & opts);
options current_options();

// name reported in initialize.serverInfo
std::string server_name();
std::string version();

// true when a native backend for this platform is compiled in
bool platform_supported();

// names of the tools this platform exposes, in catalog order
std::vector<std::string> tool_names();

// MCP "tools/list" result object: {"tools":[{"name":...}]}
std::string tools_list_json();

// MCP "tools/call" result object: {"content":[...], "isError":bool}
std::string call_tool_json(const std::string & name, const std::string & arguments_json);

// handle one JSON-RPC 2.0 message (request or notification).
// returns the serialized response, or an empty string for notifications.
std::string handle_message(const std::string & request_json);

} // namespace mcp_win
