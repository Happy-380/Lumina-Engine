// Lumina-Engine-winmcp — native MCP server for Windows desktop automation.
//
//   Lumina-Engine-winmcp                     speak MCP JSON-RPC on stdin/stdout
//   Lumina-Engine-winmcp --list-tools        print the tool catalog as JSON
//   Lumina-Engine-winmcp --call click '{"x":10,"y":20}'
//   Lumina-Engine-winmcp --selftest          run the read-only tools once
//
// Every tool is implemented inside Lumina-Engine (C++ only, no Python and no
// dependency on the upstream Windows-MCP server). The same dispatch backs
// `Lumina-Engine-server --win-tools` and its POST /mcp endpoint.

#include "mcp-win.h"

#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

namespace {

void print_usage() {
    std::fprintf(stderr,
        "usage: Lumina-Engine-winmcp [options]\n"
        "\n"
        "options:\n"
        "  --list-tools           print the MCP tool catalog and exit\n"
        "  --call NAME [JSON]     run one tool with the given JSON arguments and exit\n"
        "  --selftest             run the read-only tools once and report a summary\n"
        "  --allow-dangerous      permit power-state / system settings / registry changes\n"
        "  --no-input             disable synthetic mouse and keyboard input\n"
        "  --dry-run              never inject input, never write files or the clipboard\n"
        "  --max-screenshot-width N   downscale captures to at most N pixels wide (default 1280)\n"
        "  --screenshot-dir PATH  where screenshots are written (default %%TEMP%%/lumina-winmcp)\n"
        "  --log PATH             append one line per tool call\n"
        "  --version              print the version and exit\n"
        "  -h, --help             print this help and exit\n"
        "\n"
        "with no options the process speaks MCP (JSON-RPC 2.0, one message per line)\n"
        "on stdin/stdout; stdout is reserved for protocol messages.\n");
}

void report(const std::string & name, const std::string & result) {
    std::printf("== %s\n%s\n\n", name.c_str(), result.c_str());
}

} // namespace

int main(int argc, char ** argv) {
    mcp_win::options opts;
    bool list_tools = false;
    bool selftest = false;
    bool version = false;
    bool help = false;
    std::string call_name;
    std::string call_args = "{}";

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--list-tools") {
            list_tools = true;
        } else if (a == "--selftest") {
            selftest = true;
        } else if (a == "--version") {
            version = true;
        } else if (a == "-h" || a == "--help") {
            help = true;
        } else if (a == "--allow-dangerous") {
            opts.allow_dangerous = true;
        } else if (a == "--no-input") {
            opts.allow_input = false;
        } else if (a == "--dry-run") {
            opts.dry_run = true;
        } else if (a == "--max-screenshot-width") {
            opts.max_screenshot_width = std::atoi(next("--max-screenshot-width").c_str());
        } else if (a == "--screenshot-dir") {
            opts.screenshot_dir = next("--screenshot-dir");
        } else if (a == "--log") {
            opts.log_file = next("--log");
        } else if (a == "--call") {
            call_name = next("--call");
            if (i + 1 < argc && argv[i + 1][0] == '{') {
                call_args = argv[++i];
            }
        } else {
            std::fprintf(stderr, "error: unknown argument \"%s\"\n", a.c_str());
            print_usage();
            return 2;
        }
    }

    if (help) {
        print_usage();
        return 0;
    }
    if (version) {
        std::printf("Lumina-Engine-winmcp %s (native MCP server, build 37)\n", mcp_win::version().c_str());
        return 0;
    }

    mcp_win::configure(opts);

    if (list_tools) {
        std::printf("%s\n", mcp_win::tools_list_json().c_str());
        return 0;
    }
    if (!call_name.empty()) {
        const std::string result = mcp_win::call_tool_json(call_name, call_args);
        std::printf("%s\n", result.c_str());
        return result.find("\"isError\":true") == std::string::npos ? 0 : 1;
    }
    if (selftest) {
        // read-only tools really run; input stays disabled so the self-test is safe
        mcp_win::options safe = opts;
        safe.allow_input = false;
        safe.dry_run = false;
        mcp_win::configure(safe);
        std::printf("Lumina-Engine-winmcp %s self-test (input disabled, read-only tools)\n\n",
                    mcp_win::version().c_str());
        const char * names[] = {"system_info", "list_windows", "shell", "read_file", "list_dir", "list_processes"};
        int failures = 0;
        for (const char * n : names) {
            std::string args = "{}";
            if (std::strcmp(n, "shell") == 0) {
                args = "{\"command\":\"echo lumina-winmcp-ok\"}";
            } else if (std::strcmp(n, "read_file") == 0) {
                std::string exe = argv[0];
                std::string escaped;
                for (char c : exe) {
                    if (c == '\\' || c == '"') {
                        escaped.push_back('\\');
                    }
                    escaped.push_back(c);
                }
                args = "{\"path\":\"" + escaped + "\",\"max_bytes\":64}";
            } else if (std::strcmp(n, "list_dir") == 0) {
                args = "{\"path\":\".\",\"limit\":5}";
            }
            const std::string r = mcp_win::call_tool_json(n, args);
            if (r.find("\"isError\":true") != std::string::npos) {
                failures++;
            }
            report(n, r.size() > 600 ? r.substr(0, 600) + "..." : r);
        }
        std::printf("self-test: %d tool(s), %d failure(s)\n",
                    (int) (sizeof(names) / sizeof(names[0])), failures);
        return failures == 0 ? 0 : 1;
    }

    // stdio JSON-RPC loop: one message per line, responses only on stdout
    std::ios::sync_with_stdio(false);
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const std::string response = mcp_win::handle_message(line);
        if (!response.empty()) {
            std::fwrite(response.data(), 1, response.size(), stdout);
            std::fputc('\n', stdout);
            std::fflush(stdout);
        }
    }
    return 0;
}
