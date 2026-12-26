// mcp-win.cpp — native desktop-automation tools for Lumina-Engine (Build 37).
//
// Everything is implemented here directly on top of the platform APIs; there is
// no external server process and no Python dependency. The Windows backend uses
// Win32 + GDI+ (screen capture, window enumeration, SendInput, clipboard).
// macOS/Linux builds a portable subset (shell, files, system info).

#include "mcp-win.h"
#include "math-engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using json = nlohmann::json;

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    include <shellapi.h>
#    ifndef PW_RENDERFULLCONTENT
#        define PW_RENDERFULLCONTENT 0x00000002
#    endif
#    include <tlhelp32.h>
#    include <psapi.h>
#    include <winternl.h>
#    include <objidl.h>
#    include <gdiplus.h>
#    ifndef MOD_NOREPEAT
#        define MOD_NOREPEAT 0x4000
#    endif
#else
#    include <sys/types.h>
#    include <sys/wait.h>
#    include <unistd.h>
#endif

namespace mcp_win {
namespace {

constexpr const char * kServerName = "lumina-winmcp";
constexpr const char * kVersion = "1.0.0";
constexpr const char * kProtocolDefault = "2024-11-05";
constexpr size_t kMaxToolOutput = 256 * 1024; // bytes of text a single tool may return
constexpr int kMaxToolTimeoutMs = 300 * 1000;

std::mutex g_opt_mutex;
options g_opt;

options get_opt() {
    std::lock_guard<std::mutex> lock(g_opt_mutex);
    return g_opt;
}

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

std::string now_string() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d%02d%02d-%02d%02d%02d",
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec);
    return buf;
}

void log_call(const std::string & tool, const std::string & args, const std::string & status) {
    const auto opts = get_opt();
    if (opts.log_file.empty()) {
        return;
    }
    std::ofstream f(opts.log_file, std::ios::app | std::ios::binary);
    if (!f) {
        return;
    }
    std::string a = args;
    std::replace(a.begin(), a.end(), '\n', ' ');
    if (a.size() > 400) {
        a = a.substr(0, 400) + "...";
    }
    f << now_string() << "\t" << tool << "\t" << status << "\t" << a << "\n";
}

std::string lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

size_t utf8_code_points(const std::string & s) {
    size_t n = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) {
            n++;
        }
    }
    return n;
}

std::string truncate_utf8(const std::string & s, size_t max_bytes) {
    if (s.size() <= max_bytes) {
        return s;
    }
    size_t cut = max_bytes;
    while (cut > 0 && ((unsigned char) s[cut] & 0xC0) == 0x80) {
        cut--;
    }
    return s.substr(0, cut) + "\n... [output truncated]";
}

bool json_get_bool(const json & j, const char * key, bool def) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_boolean()) {
        return def;
    }
    return it->get<bool>();
}

int json_get_int(const json & j, const char * key, int def) {
    auto it = j.find(key);
    if (it == j.end()) {
        return def;
    }
    if (it->is_number_integer()) {
        return it->get<int>();
    }
    if (it->is_number_float()) {
        return (int) it->get<double>();
    }
    if (it->is_string()) {
        try {
            return std::stoi(it->get<std::string>());
        } catch (...) {
            return def;
        }
    }
    return def;
}

std::string json_get_str(const json & j, const char * key, const std::string & def = std::string()) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_string()) {
        return def;
    }
    return it->get<std::string>();
}

json text_part(const std::string & text) {
    return json{{"type", "text"}, {"text", text}};
}

json ok_result(const json & payload) {
    return json{{"content", json::array({text_part(payload.is_string() ? payload.get<std::string>() : payload.dump(2))})},
                {"isError", false}};
}

// MCP tool result with a single text payload
json ok_text(const std::string & text) {
    return json{{"content", json::array({text_part(text)})}, {"isError", false}};
}

#ifdef _WIN32
// ===========================================================================
// Windows backend
// ===========================================================================

std::string wide_to_utf8(const std::wstring & w) {
    if (w.empty()) {
        return std::string();
    }
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) {
        return std::string();
    }
    std::string out((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), &out[0], n, nullptr, nullptr);
    return out;
}

std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) {
        return std::wstring();
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) {
        return std::wstring();
    }
    std::wstring out((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), &out[0], n);
    return out;
}

std::string format_win_error(DWORD err) {
    wchar_t * buf = nullptr;
    const DWORD n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                       FORMAT_MESSAGE_IGNORE_INSERTS,
                                   nullptr, err, 0, (LPWSTR) &buf, 0, nullptr);
    std::string msg;
    if (n && buf) {
        msg = wide_to_utf8(std::wstring(buf, n));
        LocalFree(buf);
    }
    while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r' || msg.back() == ' ')) {
        msg.pop_back();
    }
    return msg.empty() ? ("error " + std::to_string(err)) : msg;
}

std::string temp_dir() {
    wchar_t buf[MAX_PATH * 2] = {0};
    const DWORD n = GetTempPathW((DWORD) (sizeof(buf) / sizeof(buf[0])), buf);
    if (n == 0) {
        return ".";
    }
    std::wstring w(buf, n);
    while (!w.empty() && (w.back() == L'\\' || w.back() == L'/')) {
        w.pop_back();
    }
    return wide_to_utf8(w);
}

std::string path_join(const std::string & a, const std::string & b) {
    if (a.empty()) {
        return b;
    }
    if (a.back() == '\\' || a.back() == '/') {
        return a + b;
    }
    return a + "\\" + b;
}

bool ensure_dir(const std::string & path) {
    const std::wstring w = utf8_to_wide(path);
    if (w.empty()) {
        return false;
    }
    if (CreateDirectoryW(w.c_str(), nullptr) != 0 || GetLastError() == ERROR_ALREADY_EXISTS) {
        return true;
    }
    std::wstring parent = w;
    const size_t pos = parent.find_last_of(L"\\/");
    if (pos != std::wstring::npos && pos > 2) {
        parent = parent.substr(0, pos);
        if (ensure_dir(wide_to_utf8(parent))) {
            return CreateDirectoryW(w.c_str(), nullptr) != 0 || GetLastError() == ERROR_ALREADY_EXISTS;
        }
    }
    return false;
}

bool is_elevated() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) {
        return false;
    }
    TOKEN_ELEVATION elevation{};
    DWORD size = 0;
    bool elevated = false;
    if (GetTokenInformation(token, TokenElevation, &elevation, sizeof(elevation), &size)) {
        elevated = elevation.TokenIsElevated != 0;
    }
    CloseHandle(token);
    return elevated;
}

// ---------------------------------------------------------------------------
// danger policy: the model must not be able to power off the machine, flip
// system settings, or rewrite the Windows installation behind the user's back
// ---------------------------------------------------------------------------

bool is_dangerous_command(const std::string & raw) {
    const std::string cmd = " " + lower_ascii(raw) + " ";
    static const char * blocked[] = {
        "shutdown", "restart-computer", "stop-computer", "logoff", "bcdedit", "diskpart",
        "vssadmin", "wbadmin", "reg add", "reg delete", "reg import", "regedit",
        "set-executionpolicy", "net user", "net localgroup", "sc stop", "sc delete",
        "stop-service", "set-service", "disable-netadapter", "netsh int", "netsh interface",
        "set-mppreference", "set-netfirewallprofile", "takeown", "icacls c:\\windows",
        "rd /s c:\\", "rmdir /s c:\\", "del /f /s c:\\", "remove-item c:\\windows",
        "systempropertiesadvanced", "ms-settings:", "taskkill /f /im winlogon",
        "gpedit", "secpol", "lusrmgr", "services.msc", "diskmgmt", "devmgmt",
        "wininit", "userpasswords", "wmic os where", "powercfg", "cipher /w",
    };
    for (const char * b : blocked) {
        if (cmd.find(b) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool is_protected_path(const std::string & path) {
    std::string p = lower_ascii(path);
    std::replace(p.begin(), p.end(), '/', '\\');
    wchar_t win_dir[MAX_PATH * 2] = {0};
    const UINT n = GetWindowsDirectoryW(win_dir, (UINT) (sizeof(win_dir) / sizeof(win_dir[0])));
    if (n > 0) {
        std::string wd = lower_ascii(wide_to_utf8(std::wstring(win_dir, n)));
        std::replace(wd.begin(), wd.end(), '/', '\\');
        if (!wd.empty() && p.rfind(wd, 0) == 0) {
            return true;
        }
    }
    static const char * blocked[] = {"\\system volume information", "\\$recycle.bin", "\\windows\\system32"};
    for (const char * b : blocked) {
        if (p.find(b) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// input injection
// ---------------------------------------------------------------------------

void send_inputs(std::vector<INPUT> & inputs) {
    if (inputs.empty()) {
        return;
    }
    if (SendInput((UINT) inputs.size(), inputs.data(), sizeof(INPUT)) != inputs.size()) {
        throw std::runtime_error("SendInput failed: " + format_win_error(GetLastError()));
    }
}

WORD vk_from_token(const std::string & raw) {
    const std::string t = lower_ascii(raw);
    if (t == "ctrl" || t == "control")            return VK_CONTROL;
    if (t == "shift")                             return VK_SHIFT;
    if (t == "alt")                               return VK_MENU;
    if (t == "win" || t == "meta" || t == "super") return VK_LWIN;
    if (t == "enter" || t == "return")             return VK_RETURN;
    if (t == "tab")                               return VK_TAB;
    if (t == "esc" || t == "escape")               return VK_ESCAPE;
    if (t == "space")                             return VK_SPACE;
    if (t == "backspace" || t == "bksp")           return VK_BACK;
    if (t == "delete" || t == "del")                return VK_DELETE;
    if (t == "insert" || t == "ins")                return VK_INSERT;
    if (t == "home")                              return VK_HOME;
    if (t == "end")                               return VK_END;
    if (t == "pageup" || t == "pgup")               return VK_PRIOR;
    if (t == "pagedown" || t == "pgdn")             return VK_NEXT;
    if (t == "up")                                return VK_UP;
    if (t == "down")                              return VK_DOWN;
    if (t == "left")                              return VK_LEFT;
    if (t == "right")                             return VK_RIGHT;
    if (t == "capslock")                          return VK_CAPITAL;
    if (t == "printscreen")                       return VK_SNAPSHOT;
    if (t == "menu" || t == "apps")                 return VK_APPS;
    if (t.size() >= 2 && t[0] == 'f') {
        try {
            const int n = std::stoi(t.substr(1));
            if (n >= 1 && n <= 24) {
                return (WORD) (VK_F1 + n - 1);
            }
        } catch (...) {
        }
    }
    if (raw.size() == 1) {
        const SHORT vk = VkKeyScanA(raw[0]);
        if (vk != -1) {
            return (WORD) (vk & 0xFF);
        }
    }
    return 0;
}

struct key_combo {
    std::vector<WORD> modifiers;
    WORD key = 0;
};

key_combo parse_combo(const std::string & spec) {
    key_combo combo;
    std::vector<std::string> parts;
    std::string cur;
    for (char c : spec) {
        if (c == '+' && !cur.empty()) {
            parts.push_back(cur);
            cur.clear();
            continue;
        }
        cur.push_back(c);
    }
    if (!cur.empty()) {
        parts.push_back(cur);
    }
    if (parts.empty()) {
        throw std::runtime_error("empty key specification");
    }
    for (size_t i = 0; i + 1 < parts.size(); i++) {
        const WORD vk = vk_from_token(parts[i]);
        if (vk == 0) {
            throw std::runtime_error("unknown modifier \"" + parts[i] + "\"");
        }
        combo.modifiers.push_back(vk);
    }
    combo.key = vk_from_token(parts.back());
    if (combo.key == 0) {
        throw std::runtime_error("unknown key \"" + parts.back() + "\"");
    }
    return combo;
}

// keyboard + mouse input is refused unless it is explicitly allowed and not
// running in dry-run mode; this keeps tests (and the /mcp endpoint) safe
void guard_input(const char * what) {
    const auto opts = get_opt();
    if (opts.dry_run) {
        throw std::runtime_error(std::string("dry-run: ") + what + " was not sent (input is disabled)");
    }
    if (!opts.allow_input) {
        throw std::runtime_error(std::string("blocked: ") + what + " is disabled (start with input allowed)");
    }
}

void move_cursor(int x, int y) {
    if (!SetCursorPos(x, y)) {
        throw std::runtime_error("SetCursorPos failed: " + format_win_error(GetLastError()));
    }
}

json tool_click(const json & args) {
    const int x = json_get_int(args, "x", -1);
    const int y = json_get_int(args, "y", -1);
    const std::string button = lower_ascii(json_get_str(args, "button", "left"));
    int count = json_get_int(args, "count", 1);
    count = std::max(1, std::min(count, 3));

    DWORD down = MOUSEEVENTF_LEFTDOWN, up = MOUSEEVENTF_LEFTUP;
    if (button == "right") {
        down = MOUSEEVENTF_RIGHTDOWN;
        up = MOUSEEVENTF_RIGHTUP;
    } else if (button == "middle") {
        down = MOUSEEVENTF_MIDDLEDOWN;
        up = MOUSEEVENTF_MIDDLEUP;
    } else if (button != "left") {
        throw std::runtime_error("button must be left, right or middle");
    }

    const auto opts = get_opt();
    if (x >= 0 && y >= 0 && !opts.dry_run) {
        move_cursor(x, y);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }

    guard_input("mouse click");
    for (int i = 0; i < count; i++) {
        std::vector<INPUT> in(2);
        in[0].type = INPUT_MOUSE;
        in[0].mi.dwFlags = down;
        in[1].type = INPUT_MOUSE;
        in[1].mi.dwFlags = up;
        send_inputs(in);
        if (i + 1 < count) {
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
        }
    }
    return ok_result(json{{"ok", true}, {"button", button}, {"count", count}, {"x", x}, {"y", y}});
}

json tool_move(const json & args) {
    const int x = json_get_int(args, "x", 0);
    const int y = json_get_int(args, "y", 0);
    if (x == 0 && y == 0 && !args.contains("x") && !args.contains("y")) {
        throw std::runtime_error("x and y are required");
    }
    guard_input("mouse move");
    move_cursor(x, y);
    return ok_result(json{{"ok", true}, {"x", x}, {"y", y}});
}

json tool_scroll(const json & args) {
    const int delta = json_get_int(args, "delta", 0);
    if (delta == 0) {
        throw std::runtime_error("delta is required (positive scrolls up)");
    }
    const int x = json_get_int(args, "x", -1);
    const int y = json_get_int(args, "y", -1);
    const auto opts = get_opt();
    if (x >= 0 && y >= 0 && !opts.dry_run) {
        move_cursor(x, y);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    guard_input("mouse scroll");
    std::vector<INPUT> in(1);
    in[0].type = INPUT_MOUSE;
    in[0].mi.dwFlags = MOUSEEVENTF_WHEEL;
    in[0].mi.mouseData = (DWORD) (delta * WHEEL_DELTA);
    send_inputs(in);
    return ok_result(json{{"ok", true}, {"delta", delta}});
}

json tool_type_text(const json & args) {
    const std::string text = json_get_str(args, "text");
    if (text.empty()) {
        throw std::runtime_error("text is required");
    }
    const int interval = std::max(0, std::min(json_get_int(args, "interval_ms", 0), 500));
    const int limit = std::min(20000, json_get_int(args, "max_chars", 4000));
    const std::string body = text.size() > (size_t) limit ? text.substr(0, (size_t) limit) : text;

    if (is_dangerous_command(body)) {
        const auto opts = get_opt();
        if (!opts.allow_dangerous) {
            throw std::runtime_error("blocked: the text contains a potentially dangerous command (use --allow-dangerous)");
        }
    }

    guard_input("keyboard typing");

    const std::wstring w = utf8_to_wide(body);
    for (wchar_t ch : w) {
        std::vector<INPUT> in(2);
        if (ch == L'\n' || ch == L'\r') {
            in[0].type = INPUT_KEYBOARD;
            in[0].ki.wVk = VK_RETURN;
            in[1] = in[0];
            in[1].ki.dwFlags = KEYEVENTF_KEYUP;
        } else if (ch == L'\t') {
            in[0].type = INPUT_KEYBOARD;
            in[0].ki.wVk = VK_TAB;
            in[1] = in[0];
            in[1].ki.dwFlags = KEYEVENTF_KEYUP;
        } else {
            in[0].type = INPUT_KEYBOARD;
            in[0].ki.wScan = ch;
            in[0].ki.dwFlags = KEYEVENTF_UNICODE;
            in[1] = in[0];
            in[1].ki.dwFlags = KEYEVENTF_UNICODE | KEYEVENTF_KEYUP;
        }
        send_inputs(in);
        if (interval > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(interval));
        }
    }
    return ok_result(json{{"ok", true}, {"chars", (int) utf8_code_points(body)}});
}

json tool_press_keys(const json & args) {
    std::string spec = json_get_str(args, "keys");
    if (spec.empty()) {
        spec = json_get_str(args, "key");
    }
    if (spec.empty()) {
        throw std::runtime_error("keys is required (for example \"ctrl+shift+s\" or \"enter\")");
    }
    int repeat = std::max(1, std::min(json_get_int(args, "repeat", 1), 50));

    std::vector<std::string> combos;
    {
        std::string cur;
        for (char c : spec) {
            if (c == ',' || c == ' ') {
                if (!cur.empty()) {
                    combos.push_back(cur);
                    cur.clear();
                }
                continue;
            }
            cur.push_back(c);
        }
        if (!cur.empty()) {
            combos.push_back(cur);
        }
    }
    std::vector<key_combo> parsed;
    for (const auto & c : combos) {
        parsed.push_back(parse_combo(c));
    }

    guard_input("key press");
    for (int r = 0; r < repeat; r++) {
        for (const auto & combo : parsed) {
            std::vector<INPUT> down;
            for (WORD m : combo.modifiers) {
                INPUT in{};
                in.type = INPUT_KEYBOARD;
                in.ki.wVk = m;
                down.push_back(in);
            }
            INPUT k{};
            k.type = INPUT_KEYBOARD;
            k.ki.wVk = combo.key;
            down.push_back(k);
            send_inputs(down);

            std::vector<INPUT> up;
            for (auto it = down.rbegin(); it != down.rend(); ++it) {
                INPUT in = *it;
                in.ki.dwFlags = KEYEVENTF_KEYUP;
                up.push_back(in);
            }
            send_inputs(up);
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
    }
    return ok_result(json{{"ok", true}, {"keys", spec}, {"repeat", repeat}});
}

// ---------------------------------------------------------------------------
// clipboard
// ---------------------------------------------------------------------------

json tool_clipboard_read(const json &) {
    std::string out;
    if (!OpenClipboard(nullptr)) {
        throw std::runtime_error("OpenClipboard failed: " + format_win_error(GetLastError()));
    }
    HANDLE h = GetClipboardData(CF_UNICODETEXT);
    if (h) {
        auto * p = (const wchar_t *) GlobalLock(h);
        if (p) {
            out = wide_to_utf8(p);
            GlobalUnlock(h);
        }
    }
    CloseClipboard();
    return ok_result(json{{"chars", (int) utf8_code_points(out)}, {"text", truncate_utf8(out, kMaxToolOutput)}});
}

json tool_clipboard_write(const json & args) {
    const std::string text = json_get_str(args, "text");
    if (text.empty() && !args.contains("text")) {
        throw std::runtime_error("text is required");
    }
    const auto opts = get_opt();
    if (opts.dry_run) {
        throw std::runtime_error("dry-run: clipboard was not modified");
    }
    const std::wstring w = utf8_to_wide(text);
    if (!OpenClipboard(nullptr)) {
        throw std::runtime_error("OpenClipboard failed: " + format_win_error(GetLastError()));
    }
    EmptyClipboard();
    const size_t bytes = (w.size() + 1) * sizeof(wchar_t);
    HGLOBAL mem = GlobalAlloc(GMEM_MOVEABLE, bytes);
    if (!mem) {
        CloseClipboard();
        throw std::runtime_error("GlobalAlloc failed");
    }
    if (auto * p = (wchar_t *) GlobalLock(mem)) {
        std::memcpy(p, w.c_str(), bytes);
        GlobalUnlock(mem);
        SetClipboardData(CF_UNICODETEXT, mem);
    }
    CloseClipboard();
    return ok_result(json{{"ok", true}, {"chars", (int) utf8_code_points(text)}});
}

// ---------------------------------------------------------------------------
// shell
// ---------------------------------------------------------------------------

struct proc_result {
    std::string output;
    DWORD exit_code = (DWORD) -1;
    bool timed_out = false;
};

proc_result run_process(const std::wstring & cmdline, const std::wstring & cwd, DWORD timeout_ms) {
    proc_result res;

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) {
        throw std::runtime_error("CreatePipe failed: " + format_win_error(GetLastError()));
    }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    si.hStdInput = nullptr;

    PROCESS_INFORMATION pi{};
    std::wstring mutable_cmd = cmdline;
    const DWORD flags = CREATE_NO_WINDOW;
    if (!CreateProcessW(nullptr, &mutable_cmd[0], nullptr, nullptr, TRUE, flags, nullptr,
                        cwd.empty() ? nullptr : cwd.c_str(), &si, &pi)) {
        const DWORD err = GetLastError();
        CloseHandle(rd);
        CloseHandle(wr);
        throw std::runtime_error("CreateProcess failed: " + format_win_error(err));
    }
    CloseHandle(wr);

    const auto start = std::chrono::steady_clock::now();
    char buf[4096];
    bool truncated = false;
    for (;;) {
        DWORD avail = 0;
        if (PeekNamedPipe(rd, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            DWORD got = 0;
            if (ReadFile(rd, buf, (DWORD) std::min<size_t>(sizeof(buf), avail), &got, nullptr) && got > 0) {
                if (res.output.size() < kMaxToolOutput) {
                    res.output.append(buf, got);
                    if (res.output.size() > kMaxToolOutput) {
                        res.output.resize(kMaxToolOutput);
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }

        if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
            for (;;) {
                DWORD got = 0;
                if (!ReadFile(rd, buf, (DWORD) sizeof(buf), &got, nullptr) || got == 0) {
                    break;
                }
                if (res.output.size() < kMaxToolOutput) {
                    res.output.append(buf, got);
                } else {
                    truncated = true;
                }
            }
            break;
        }
        if (timeout_ms > 0 &&
            std::chrono::steady_clock::now() - start > std::chrono::milliseconds(timeout_ms)) {
            res.timed_out = true;
            TerminateProcess(pi.hProcess, (UINT) -1);
            WaitForSingleObject(pi.hProcess, 2000);
            break;
        }
    }
    if (truncated) {
        res.output = truncate_utf8(res.output, kMaxToolOutput);
    }

    DWORD code = (DWORD) -1;
    GetExitCodeProcess(pi.hProcess, &code);
    res.exit_code = code;

    CloseHandle(rd);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    // the child writes in the OEM code page when it is a legacy tool
    if (!res.output.empty()) {
        const int wide_len = MultiByteToWideChar(CP_OEMCP, 0, res.output.data(), (int) res.output.size(), nullptr, 0);
        if (wide_len > 0 && res.output.find('\xEF') == std::string::npos) {
            std::wstring wide((size_t) wide_len, L'\0');
            MultiByteToWideChar(CP_OEMCP, 0, res.output.data(), (int) res.output.size(), &wide[0], wide_len);
            res.output = wide_to_utf8(wide);
        }
    }
    return res;
}

const wchar_t * powershell_exe() {
    static const std::wstring path = [] {
        wchar_t sys[MAX_PATH] = {0};
        const UINT n = GetSystemDirectoryW(sys, MAX_PATH);
        if (n > 0) {
            std::wstring p(sys, n);
            p += L"\\WindowsPowerShell\\v1.0\\powershell.exe";
            if (GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES) {
                return p;
            }
        }
        return std::wstring(L"powershell.exe");
    }();
    return path.c_str();
}

json tool_shell(const json & args) {
    std::string command = json_get_str(args, "command");
    if (command.empty()) {
        command = json_get_str(args, "cmd");
    }
    if (command.empty()) {
        throw std::runtime_error("command is required");
    }
    const auto opts = get_opt();
    const bool dangerous = is_dangerous_command(command);
    if (dangerous && !opts.allow_dangerous) {
        throw std::runtime_error(
            "blocked: this command can change system settings or power state; "
            "ask the user for consent and restart with --allow-dangerous");
    }
    if (opts.dry_run) {
        return ok_result(json{{"dry_run", true}, {"command", command}});
    }

    const std::string which = lower_ascii(json_get_str(args, "shell", "powershell"));
    int timeout_s = json_get_int(args, "timeout_seconds", 60);
    timeout_s = std::max(1, std::min(timeout_s, kMaxToolTimeoutMs / 1000));

    std::wstring cmdline;
    if (which == "cmd" || which == "cmd.exe") {
        cmdline = L"cmd.exe /d /s /c \"" + utf8_to_wide(command) + L"\"";
    } else {
        cmdline = std::wstring(L"\"") + powershell_exe() +
                  L"\" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command \"" +
                  utf8_to_wide(command) + L"\"";
    }

    const std::string cwd_s = json_get_str(args, "cwd");
    const proc_result r = run_process(cmdline, utf8_to_wide(cwd_s), (DWORD) timeout_s * 1000);

    return ok_result(json{
        {"ok", !r.timed_out && r.exit_code == 0},
        {"exit_code", (long long) r.exit_code},
        {"timed_out", r.timed_out},
        {"command", command},
        {"output", r.output.empty() ? std::string("(no output)") : r.output},
    });
}

// ---------------------------------------------------------------------------
// filesystem
// ---------------------------------------------------------------------------

void guard_write_path(const std::string & path) {
    const auto opts = get_opt();
    if (opts.dry_run) {
        throw std::runtime_error("dry-run: file was not written");
    }
    if (is_protected_path(path) && !opts.allow_dangerous) {
        throw std::runtime_error("blocked: refusing to write under the Windows directory (use --allow-dangerous)");
    }
}

json tool_read_file(const json & args) {
    const std::string path = json_get_str(args, "path");
    if (path.empty()) {
        throw std::runtime_error("path is required");
    }
    std::ifstream f(utf8_to_wide(path).c_str(), std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open \"" + path + "\"");
    }
    f.seekg(0, std::ios::end);
    const long long size = (long long) f.tellg();
    const long long offset = std::max(0, json_get_int(args, "offset", 0));
    const long long want = std::max(1, std::min(json_get_int(args, "max_bytes", 65536), 262144));
    f.seekg(offset, std::ios::beg);
    std::string data((size_t) std::min(want, std::max(0LL, size - offset)), '\0');
    if (!data.empty()) {
        f.read(&data[0], (std::streamsize) data.size());
        data.resize((size_t) f.gcount());
    }
    return ok_result(json{
        {"path", path},
        {"size", size},
        {"offset", offset},
        {"content", data},
        {"eof", offset + (long long) data.size() >= size},
    });
}

json tool_write_file(const json & args) {
    const std::string path = json_get_str(args, "path");
    const std::string content = json_get_str(args, "content");
    if (path.empty()) {
        throw std::runtime_error("path is required");
    }
    guard_write_path(path);
    const bool append = json_get_bool(args, "append", false);
    std::ofstream f(utf8_to_wide(path).c_str(), std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if (!f) {
        throw std::runtime_error("cannot open \"" + path + "\" for writing");
    }
    f.write(content.data(), (std::streamsize) content.size());
    if (!f) {
        throw std::runtime_error("short write to \"" + path + "\"");
    }
    return ok_result(json{{"ok", true}, {"path", path}, {"bytes", (long long) content.size()}, {"append", append}});
}

json tool_list_dir(const json & args) {
    std::string path = json_get_str(args, "path", ".");
    const bool recursive = json_get_bool(args, "recursive", false);
    const int limit = std::max(1, std::min(json_get_int(args, "limit", 200), 2000));

    json entries = json::array();
    std::string pattern = path_join(path, "*");
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW(utf8_to_wide(pattern).c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot list \"" + path + "\": " + format_win_error(GetLastError()));
    }
    int n = 0;
    do {
        const std::string name = wide_to_utf8(fd.cFileName);
        if (name == "." || name == "..") {
            continue;
        }
        const bool dir = (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        entries.push_back(json{
            {"name", name},
            {"dir", dir},
            {"size", (long long) (((unsigned long long) fd.nFileSizeHigh << 32) | fd.nFileSizeLow)},
        });
        if (++n >= limit) {
            break;
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);

    json payload{{"path", path}, {"count", (int) entries.size()}, {"entries", entries}};

    if (recursive) {
        std::vector<std::string> subdirs;
        for (const auto & e : entries) {
            if (e.value("dir", false)) {
                subdirs.push_back(e.value("name", std::string()));
            }
        }
        json nested = json::array();
        for (const auto & d : subdirs) {
            json sub_args{{"path", path_join(path, d)}, {"limit", 50}};
            try {
                json sub = tool_list_dir(sub_args);
                nested.push_back(json{{"path", path_join(path, d)}, {"entries", sub["content"][0]["text"]}});
            } catch (...) {
            }
        }
        payload["subdirectories"] = nested;
    }
    return ok_result(payload);
}

json tool_list_processes(const json & args) {
    const std::string filter = lower_ascii(json_get_str(args, "filter"));
    const int limit = std::max(1, std::min(json_get_int(args, "limit", 100), 500));

    json procs = json::array();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("CreateToolhelp32Snapshot failed: " + format_win_error(GetLastError()));
    }
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof(pe);
    int n = 0;
    if (Process32FirstW(snap, &pe)) {
        do {
            const std::string name = wide_to_utf8(pe.szExeFile);
            if (!filter.empty() && lower_ascii(name).find(filter) == std::string::npos) {
                continue;
            }
            json e{{"name", name}, {"pid", (long long) pe.th32ProcessID}, {"threads", (int) pe.cntThreads}};
            HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pe.th32ProcessID);
            if (p) {
                wchar_t path[MAX_PATH * 2] = {0};
                DWORD sz = (DWORD) (sizeof(path) / sizeof(path[0]));
                if (QueryFullProcessImageNameW(p, 0, path, &sz)) {
                    e["path"] = wide_to_utf8(std::wstring(path, sz));
                }
                CloseHandle(p);
            }
            procs.push_back(e);
            if (++n >= limit) {
                break;
            }
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    return ok_result(json{{"count", (int) procs.size()}, {"processes", procs}});
}

// ---------------------------------------------------------------------------
// GDI+ lifetime + screenshot encoding
// ---------------------------------------------------------------------------

void gdiplus_ensure() {
    static std::once_flag once;
    std::call_once(once, [] {
        Gdiplus::GdiplusStartupInput input;
        ULONG_PTR token = 0;
        Gdiplus::GdiplusStartup(&token, &input, nullptr);
        // never shut GDI+ down: the process exits shortly after, and tools may
        // still hold GDI+ objects on other threads
    });
}

int get_encoder_clsid(const wchar_t * mime, CLSID * clsid) {
    UINT num = 0, size = 0;
    Gdiplus::GetImageEncodersSize(&num, &size);
    if (size == 0) {
        return -1;
    }
    std::vector<BYTE> buf(size);
    auto * codecs = (Gdiplus::ImageCodecInfo *) buf.data();
    Gdiplus::GetImageEncoders(num, size, codecs);
    for (UINT i = 0; i < num; i++) {
        if (wcscmp(codecs[i].MimeType, mime) == 0) {
            *clsid = codecs[i].Clsid;
            return (int) i;
        }
    }
    return -1;
}

std::vector<unsigned char> encode_png(Gdiplus::Bitmap & bmp) {
    CLSID clsid;
    if (get_encoder_clsid(L"image/png", &clsid) < 0) {
        throw std::runtime_error("no PNG encoder available");
    }
    IStream * stream = nullptr;
    if (FAILED(CreateStreamOnHGlobal(nullptr, TRUE, &stream))) {
        throw std::runtime_error("CreateStreamOnHGlobal failed");
    }
    std::vector<unsigned char> out;
    if (bmp.Save(stream, &clsid, nullptr) == Gdiplus::Ok) {
        HGLOBAL hg = nullptr;
        if (SUCCEEDED(GetHGlobalFromStream(stream, &hg)) && hg) {
            const SIZE_T n = GlobalSize(hg);
            auto * p = (const unsigned char *) GlobalLock(hg);
            if (p) {
                out.assign(p, p + n);
                GlobalUnlock(hg);
            }
        }
    }
    stream->Release();
    if (out.empty()) {
        throw std::runtime_error("PNG encoding failed");
    }
    return out;
}

std::string base64_encode(const std::vector<unsigned char> & data) {
    static const char * tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((data.size() + 2) / 3 * 4);
    size_t i = 0;
    while (i + 2 < data.size()) {
        const unsigned v = ((unsigned) data[i] << 16) | ((unsigned) data[i + 1] << 8) | data[i + 2];
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]);
        out.push_back(tbl[v & 63]);
        i += 3;
    }
    if (i + 1 == data.size()) {
        const unsigned v = (unsigned) data[i] << 16;
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out += "==";
    } else if (i + 2 == data.size()) {
        const unsigned v = ((unsigned) data[i] << 16) | ((unsigned) data[i + 1] << 8);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]);
        out.push_back('=');
    }
    return out;
}

struct capture_result {
    std::vector<unsigned char> png;
    int width = 0;
    int height = 0;
};

// 24bpp keeps alpha out of the picture; a 32bpp BitBlt leaves alpha at zero and
// the PNG would come out fully transparent
capture_result capture_rect(const RECT & src, HWND hwnd, int max_width) {
    const int w = src.right - src.left;
    const int h = src.bottom - src.top;
    if (w <= 0 || h <= 0) {
        throw std::runtime_error("empty capture rectangle");
    }

    HDC screen = GetDC(nullptr);
    if (!screen) {
        throw std::runtime_error("GetDC failed");
    }
    HDC mem = CreateCompatibleDC(screen);

    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = w;
    bi.bmiHeader.biHeight = -h; // top-down
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 24;
    bi.bmiHeader.biCompression = BI_RGB;

    void * bits = nullptr;
    HBITMAP dib = CreateDIBSection(mem, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    (void) bits;
    if (!dib) {
        DeleteDC(mem);
        ReleaseDC(nullptr, screen);
        throw std::runtime_error("CreateDIBSection failed");
    }
    HGDIOBJ old = SelectObject(mem, dib);

    if (hwnd) {
        if (!PrintWindow(hwnd, mem, PW_RENDERFULLCONTENT)) {
            BitBlt(mem, 0, 0, w, h, screen, src.left, src.top, SRCCOPY);
        }
    } else {
        BitBlt(mem, 0, 0, w, h, screen, src.left, src.top, SRCCOPY | CAPTUREBLT);
    }

    SelectObject(mem, old);
    DeleteDC(mem);
    ReleaseDC(nullptr, screen);

    gdiplus_ensure();
    Gdiplus::Bitmap bmp(dib, nullptr);
    if (bmp.GetLastStatus() != Gdiplus::Ok) {
        DeleteObject(dib);
        throw std::runtime_error("GDI+ bitmap creation failed");
    }

    capture_result out;
    out.width = w;
    out.height = h;
    if (max_width > 0 && w > max_width) {
        const int sw = max_width;
        const int sh = std::max(1, (int) ((long long) h * max_width / w));
        Gdiplus::Bitmap * scaled = (Gdiplus::Bitmap *) bmp.GetThumbnailImage(sw, sh, nullptr, nullptr);
        if (!scaled || scaled->GetLastStatus() != Gdiplus::Ok) {
            delete scaled;
            DeleteObject(dib);
            throw std::runtime_error("screenshot downscale failed");
        }
        out.width = sw;
        out.height = sh;
        out.png = encode_png(*scaled);
        delete scaled;
    } else {
        out.png = encode_png(bmp);
    }
    DeleteObject(dib);
    return out;
}

RECT window_rect(HWND hwnd) {
    RECT r{};
    if (!GetWindowRect(hwnd, &r)) {
        throw std::runtime_error("GetWindowRect failed: " + format_win_error(GetLastError()));
    }
    return r;
}

std::vector<HWND> find_windows(const std::string & needle) {
    std::vector<HWND> hits;
    const std::string want = lower_ascii(needle);
    struct ctx {
        const std::string * want;
        std::vector<HWND> * hits;
    } c{&want, &hits};
    EnumWindows([](HWND hwnd, LPARAM lp) -> BOOL {
        auto * ctx_ = (ctx *) lp;
        if (!IsWindowVisible(hwnd) || GetWindow(hwnd, GW_OWNER) != nullptr) {
            return TRUE;
        }
        wchar_t title[512] = {0};
        GetWindowTextW(hwnd, title, 511);
        if (title[0] == 0) {
            return TRUE;
        }
        if (ctx_->want->empty() ||
            lower_ascii(wide_to_utf8(title)).find(*ctx_->want) != std::string::npos) {
            ctx_->hits->push_back(hwnd);
        }
        return TRUE;
    }, (LPARAM) &c);
    return hits;
}

std::string window_title(HWND hwnd) {
    wchar_t title[512] = {0};
    GetWindowTextW(hwnd, title, 511);
    return wide_to_utf8(title);
}

json rect_to_json(const RECT & r) {
    return json{{"x", (int) r.left}, {"y", (int) r.top},
                {"width", (int) (r.right - r.left)}, {"height", (int) (r.bottom - r.top)}};
}

// ---------------------------------------------------------------------------
// tools: system / windows
// ---------------------------------------------------------------------------

json tool_system_info(const json &) {
    std::string os = "Windows";
    {
        using rtl_get_version_fn = LONG(WINAPI *)(PRTL_OSVERSIONINFOW);
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        auto fn = ntdll ? (rtl_get_version_fn) GetProcAddress(ntdll, "RtlGetVersion") : nullptr;
        RTL_OSVERSIONINFOW vi{};
        vi.dwOSVersionInfoSize = sizeof(vi);
        if (fn && fn(&vi) == 0) {
            os = "Windows " + std::to_string(vi.dwMajorVersion) + "." + std::to_string(vi.dwMinorVersion) +
                 " (build " + std::to_string(vi.dwBuildNumber) + ")";
        }
    }

    wchar_t computer[MAX_COMPUTERNAME_LENGTH + 1] = {0};
    DWORD cn = MAX_COMPUTERNAME_LENGTH + 1;
    GetComputerNameW(computer, &cn);
    wchar_t user[256] = {0};
    DWORD un = 255;
    GetUserNameW(user, &un);

    SYSTEM_INFO si{};
    GetNativeSystemInfo(&si);
    const char * arch = "unknown";
    switch (si.wProcessorArchitecture) {
        case PROCESSOR_ARCHITECTURE_AMD64: arch = "x86_64"; break;
        case PROCESSOR_ARCHITECTURE_ARM64: arch = "arm64"; break;
        case PROCESSOR_ARCHITECTURE_INTEL: arch = "x86"; break;
        default: break;
    }

    json monitors = json::array();
    EnumDisplayMonitors(nullptr, nullptr, [](HMONITOR mon, HDC, LPRECT, LPARAM lp) -> BOOL {
        MONITORINFO mi{};
        mi.cbSize = sizeof(mi);
        if (GetMonitorInfoW(mon, &mi)) {
            auto * arr = (json *) lp;
            arr->push_back(json{
                {"primary", (mi.dwFlags & MONITORINFOF_PRIMARY) != 0},
                {"bounds", rect_to_json(mi.rcMonitor)},
                {"work_area", rect_to_json(mi.rcWork)},
            });
        }
        return TRUE;
    }, (LPARAM) &monitors);

    json drives = json::array();
    wchar_t mask[MAX_PATH] = {0};
    const DWORD dn = GetLogicalDriveStringsW(MAX_PATH, mask);
    for (DWORD i = 0; i < dn;) {
        std::wstring root(mask + i);
        i += (DWORD) root.size() + 1;
        if (root.empty()) {
            continue;
        }
        ULARGE_INTEGER free_b{}, total_b{};
        GetDiskFreeSpaceExW(root.c_str(), &free_b, &total_b, nullptr);
        drives.push_back(json{
            {"root", wide_to_utf8(root)},
            {"total_mb", (long long) (total_b.QuadPart / (1024 * 1024))},
            {"free_mb", (long long) (free_b.QuadPart / (1024 * 1024))},
        });
    }

    std::string cwd;
    {
        wchar_t buf[MAX_PATH * 2] = {0};
        const DWORD n = GetCurrentDirectoryW((DWORD) (sizeof(buf) / sizeof(buf[0])), buf);
        if (n > 0) {
            cwd = wide_to_utf8(std::wstring(buf, n));
        }
    }

    return ok_result(json{
        {"os", os},
        {"arch", arch},
        {"computer", wide_to_utf8(computer)},
        {"user", wide_to_utf8(user)},
        {"processors", (int) si.dwNumberOfProcessors},
        {"cwd", cwd},
        {"elevated", is_elevated()},
        {"monitors", monitors},
        {"drives", drives},
    });
}

json tool_list_windows(const json &) {
    json wins = json::array();
    std::pair<json *, HWND> ctx{&wins, GetForegroundWindow()};
    EnumWindows([](HWND hwnd, LPARAM lp) -> BOOL {
        auto * pair = (std::pair<json *, HWND> *) lp;
        if (!IsWindowVisible(hwnd)) {
            return TRUE;
        }
        wchar_t title[512] = {0};
        GetWindowTextW(hwnd, title, 511);
        if (title[0] == 0) {
            return TRUE;
        }
        wchar_t cls[256] = {0};
        GetClassNameW(hwnd, cls, 255);
        DWORD pid = 0;
        GetWindowThreadProcessId(hwnd, &pid);
        RECT r{};
        GetWindowRect(hwnd, &r);
        pair->first->push_back(json{
            {"title", wide_to_utf8(title)},
            {"class", wide_to_utf8(cls)},
            {"pid", (int) pid},
            {"rect", rect_to_json(r)},
            {"minimized", IsIconic(hwnd) != 0},
            {"maximized", IsZoomed(hwnd) != 0},
            {"active", hwnd == pair->second},
        });
        return TRUE;
    }, (LPARAM) &ctx);

    return ok_result(json{{"count", (int) wins.size()}, {"windows", wins}});
}

json tool_focus_window(const json & args) {
    const std::string title = json_get_str(args, "title");
    if (title.empty()) {
        throw std::runtime_error("title is required");
    }
    auto hits = find_windows(title);
    if (hits.empty()) {
        throw std::runtime_error("no visible window matches \"" + title + "\"");
    }
    HWND hwnd = hits.front();
    if (IsIconic(hwnd)) {
        ShowWindow(hwnd, SW_RESTORE);
    }
    if (!SetForegroundWindow(hwnd)) {
        const HWND fg = GetForegroundWindow();
        const DWORD fg_tid = fg ? GetWindowThreadProcessId(fg, nullptr) : 0;
        const DWORD my_tid = GetCurrentThreadId();
        if (fg_tid && fg_tid != my_tid) {
            AttachThreadInput(my_tid, fg_tid, TRUE);
            SetForegroundWindow(hwnd);
            AttachThreadInput(my_tid, fg_tid, FALSE);
        }
    }
    SetWindowPos(hwnd, HWND_TOP, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
    return ok_result(json{{"ok", true}, {"title", window_title(hwnd)}, {"candidates", (int) hits.size()}});
}

json tool_launch_app(const json & args) {
    const std::string app = json_get_str(args, "app");
    if (app.empty()) {
        throw std::runtime_error("app is required");
    }
    const std::string app_args = json_get_str(args, "args");
    const auto opts = get_opt();
    if (is_dangerous_command(app + " " + app_args) && !opts.allow_dangerous) {
        throw std::runtime_error("blocked: refusing to launch a potentially dangerous command (use --allow-dangerous)");
    }
    if (opts.dry_run) {
        return ok_result(json{{"dry_run", true}, {"app", app}, {"args", app_args}});
    }
    const std::wstring wapp = utf8_to_wide(app);
    const std::wstring wargs = utf8_to_wide(app_args);
    const INT_PTR code = (INT_PTR) ShellExecuteW(nullptr, L"open", wapp.c_str(),
                                                wargs.empty() ? nullptr : wargs.c_str(),
                                                nullptr, SW_SHOWNORMAL);
    if (code <= 32) {
        throw std::runtime_error("ShellExecute failed for \"" + app + "\" (code " + std::to_string(code) + ")");
    }
    return ok_result(json{{"ok", true}, {"app", app}, {"args", app_args}});
}

// ---------------------------------------------------------------------------
// tools: screenshot
// ---------------------------------------------------------------------------

json tool_screenshot(const json & args) {
    const auto opts = get_opt();
    const std::string target = lower_ascii(json_get_str(args, "target", "screen"));
    const std::string title = json_get_str(args, "window");
    const int max_width = std::max(160, std::min(json_get_int(args, "max_width", opts.max_screenshot_width), 4096));

    HWND hwnd = nullptr;
    RECT rect{};
    std::string label = target;

    if (target == "window" || (!title.empty() && target != "region")) {
        auto hits = find_windows(title);
        if (hits.empty()) {
            throw std::runtime_error("no visible window matches \"" + title + "\"");
        }
        hwnd = hits.front();
        rect = window_rect(hwnd);
        label = "window: " + window_title(hwnd);
    } else if (target == "region") {
        rect.left = json_get_int(args, "x", 0);
        rect.top = json_get_int(args, "y", 0);
        rect.right = rect.left + std::max(1, json_get_int(args, "width", 800));
        rect.bottom = rect.top + std::max(1, json_get_int(args, "height", 600));
        label = "region";
    } else if (target == "all") {
        rect.left = GetSystemMetrics(SM_XVIRTUALSCREEN);
        rect.top = GetSystemMetrics(SM_YVIRTUALSCREEN);
        rect.right = rect.left + GetSystemMetrics(SM_CXVIRTUALSCREEN);
        rect.bottom = rect.top + GetSystemMetrics(SM_CYVIRTUALSCREEN);
        label = "all screens";
    } else {
        if (target != "screen" && target != "primary") {
            throw std::runtime_error("target must be one of: screen, primary, all, window, region");
        }
        rect.left = 0;
        rect.top = 0;
        rect.right = GetSystemMetrics(SM_CXSCREEN);
        rect.bottom = GetSystemMetrics(SM_CYSCREEN);
        label = "primary screen";
    }

    capture_result cap = capture_rect(rect, hwnd, max_width);

    std::string dir = opts.screenshot_dir;
    if (dir.empty()) {
        dir = path_join(temp_dir(), "lumina-winmcp");
    }
    if (!ensure_dir(dir)) {
        dir = temp_dir();
    }
    const std::string file = path_join(dir, "screenshot-" + now_string() + ".png");
    {
        std::ofstream f(utf8_to_wide(file).c_str(), std::ios::binary);
        if (f) {
            f.write((const char *) cap.png.data(), (std::streamsize) cap.png.size());
        }
    }

    json content = json::array();
    content.push_back(json{
        {"type", "image"},
        {"data", base64_encode(cap.png)},
        {"mimeType", "image/png"},
    });
    content.push_back(text_part(json{
        {"captured", label},
        {"width", cap.width},
        {"height", cap.height},
        {"bytes", (long long) cap.png.size()},
        {"path", file},
    }.dump(2)));
    return json{{"content", content}, {"isError", false}};
}

json tool_wait(const json & args) {
    int ms = json_get_int(args, "milliseconds", 0);
    if (ms <= 0) {
        ms = (int) (1000.0 * std::max(0.0, (double) json_get_int(args, "seconds", 1)));
    }
    ms = std::max(0, std::min(ms, 120000));
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    return ok_result(json{{"ok", true}, {"waited_ms", ms}});
}

#else // _WIN32
// ===========================================================================
// portable subset (macOS / Linux): shell, files, system info, processes
// desktop input + screen capture are Windows-only
// ===========================================================================

std::string utf8_to_local(const std::string & s) { return s; }

bool is_dangerous_command(const std::string & raw) {
    const std::string cmd = " " + lower_ascii(raw) + " ";
    static const char * blocked[] = {
        "shutdown", "reboot", "halt", "poweroff", "systemctl poweroff", "systemctl reboot",
        "sudo ", "passwd", "visudo", "iptables", "ufw ", "diskutil erase", "dd if=", "> /dev/sd",
        "mkfs", "chown root", "chmod 777 /etc", "launchctl unload", "csrutil",
    };
    for (const char * b : blocked) {
        if (cmd.find(b) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool is_protected_path(const std::string & path) {
    static const char * blocked[] = {"/etc/", "/system/", "/usr/bin/", "/bin/", "/boot/", "/private/etc/"};
    const std::string p = lower_ascii(path);
    for (const char * b : blocked) {
        if (p.rfind(b, 0) == 0) {
            return true;
        }
    }
    return false;
}

bool is_elevated() { return geteuid() == 0; }

json tool_system_info(const json &) {
    return ok_result(json{{"os", "posix"}, {"elevated", is_elevated()}});
}

json tool_shell(const json & args) {
    std::string command = json_get_str(args, "command");
    if (command.empty()) {
        throw std::runtime_error("command is required");
    }
    const auto opts = get_opt();
    if (is_dangerous_command(command) && !opts.allow_dangerous) {
        throw std::runtime_error("blocked: this command can change system settings or power state");
    }
    if (opts.dry_run) {
        return ok_result(json{{"dry_run", true}, {"command", command}});
    }
    std::string full = command + " 2>&1";
    FILE * p = popen(full.c_str(), "r");
    if (!p) {
        throw std::runtime_error("popen failed");
    }
    std::string out;
    char buf[4096];
    while (fgets(buf, sizeof(buf), p)) {
        out += buf;
        if (out.size() > kMaxToolOutput) {
            out = truncate_utf8(out, kMaxToolOutput);
            break;
        }
    }
    const int status = pclose(p);
    return ok_result(json{{"exit_code", WIFEXITED(status) ? WEXITSTATUS(status) : -1}, {"output", out}});
}

json tool_read_file(const json & args) {
    const std::string path = json_get_str(args, "path");
    if (path.empty()) {
        throw std::runtime_error("path is required");
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open \"" + path + "\"");
    }
    f.seekg(0, std::ios::end);
    const long long size = (long long) f.tellg();
    const long long offset = std::max(0, json_get_int(args, "offset", 0));
    const long long want = std::max(1, std::min(json_get_int(args, "max_bytes", 65536), 262144));
    f.seekg(offset, std::ios::beg);
    std::string data((size_t) std::min(want, std::max(0LL, size - offset)), '\0');
    if (!data.empty()) {
        f.read(&data[0], (std::streamsize) data.size());
        data.resize((size_t) f.gcount());
    }
    return ok_result(json{{"path", path}, {"size", size}, {"content", data},
                          {"eof", offset + (long long) data.size() >= size}});
}

json tool_write_file(const json & args) {
    const std::string path = json_get_str(args, "path");
    const std::string content = json_get_str(args, "content");
    if (path.empty()) {
        throw std::runtime_error("path is required");
    }
    const auto opts = get_opt();
    if (opts.dry_run) {
        throw std::runtime_error("dry-run: file was not written");
    }
    if (is_protected_path(path) && !opts.allow_dangerous) {
        throw std::runtime_error("blocked: refusing to write to a system path");
    }
    std::ofstream f(path, std::ios::binary | (json_get_bool(args, "append", false) ? std::ios::app : std::ios::trunc));
    if (!f) {
        throw std::runtime_error("cannot open \"" + path + "\" for writing");
    }
    f.write(content.data(), (std::streamsize) content.size());
    return ok_result(json{{"ok", true}, {"path", path}, {"bytes", (long long) content.size()}});
}

json tool_list_dir(const json & args) {
    const std::string path = json_get_str(args, "path", ".");
    const int limit = std::max(1, std::min(json_get_int(args, "limit", 200), 2000));
    std::string out;
    const std::string cmd = "ls -la \"" + path + "\" 2>&1 | head -" + std::to_string(limit);
    FILE * p = popen(cmd.c_str(), "r");
    if (!p) {
        throw std::runtime_error("popen failed");
    }
    char buf[4096];
    while (fgets(buf, sizeof(buf), p)) {
        out += buf;
    }
    pclose(p);
    return ok_text(out);
}

json tool_list_processes(const json & args) {
    const std::string filter = json_get_str(args, "filter");
    const int limit = std::max(1, std::min(json_get_int(args, "limit", 100), 500));
    std::string cmd = "ps -Ao pid,comm 2>&1 | head -" + std::to_string(limit);
    if (!filter.empty()) {
        cmd = std::string("ps -Ao pid,comm 2>&1 | grep -i \"") + filter + "\" | head -" + std::to_string(limit);
    }
    FILE * p = popen(cmd.c_str(), "r");
    if (!p) {
        throw std::runtime_error("popen failed");
    }
    std::string out;
    char buf[4096];
    while (fgets(buf, sizeof(buf), p)) {
        out += buf;
    }
    pclose(p);
    return ok_text(out);
}

json tool_wait(const json & args) {
    int ms = json_get_int(args, "milliseconds", 0);
    if (ms <= 0) {
        ms = (int) (1000.0 * std::max(0.0, (double) json_get_int(args, "seconds", 1)));
    }
    ms = std::max(0, std::min(ms, 120000));
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    return ok_result(json{{"ok", true}, {"waited_ms", ms}});
}

#endif // _WIN32

// ===========================================================================
// calculator (cross-platform, pure C++)
// ===========================================================================

json schema_calculate() {
    const char * expr_desc =
        "Expression, algebra command, or equation(s) to solve. "
        "Examples: '2+3*4', '1/3+1/6', 'sqrt(8)', 'ln(e^3)', 'sin(30)' (with angle_unit='deg'), "
        "'factor(x^2-5x+6)', 'expand((x+1)^3)', 'solve(x^2-5x+6=0, x)', "
        "'solve(x+y=5, x-y=1, {x,y})', 'solve(x+y=5, x-y=1)' or 'x+y=5; x-y=1'. "
        "Use * for multiplication, ^ for powers, ( ) or [ ] for grouping, pi and e for constants. "
        "Functions: sqrt, cbrt, abs, ln, log(x[,base]), sin, cos, tan, asin, acos, atan, "
        "sinh, cosh, tanh, floor, ceil, round, min, max, gcd, lcm, fact. "
        "Algebra: simplify(expr), expand(expr), factor(expr). "
        "Solve one equation: solve(equation, variable) or solve(equation); "
        "solve a system: solve(eq1, eq2, ..., {x, y, ...}) or put equations in {...}. "
        "A bare equation with '=' is also solved. "
        "Write angles as '30deg' or '1rad' to override angle_unit for a single value.";
    return json{{"type", "object"},
                {"properties", {
                    {"expression", {{"type", "string"}, {"description", expr_desc}}},
                    {"angle_unit", {{"type", "string"}, {"enum", json::array({"rad", "deg"})},
                                    {"description", "Unit for plain-number trig arguments: 'rad' (default) or 'deg'. With 'deg', sin(30) = 1/2."}}},
                    {"result_form", {{"type", "string"}, {"enum", json::array({"both", "exact", "decimal"})},
                                     {"description", "How to show the result. 'both' (default): exact symbolic form plus a decimal approximation. 'exact': keep fractions, radicals such as sqrt(2), pi and e, without decimal approximation. 'decimal': decimal number only."}}},
                    {"decimal_places", {{"type", "integer"}, {"minimum", -1}, {"maximum", 15},
                                        {"description", "Decimal places for approximations, 0..15. Use 3 for three decimal places (e.g. sqrt(2) -> 1.414, 1/3 -> 0.333). Default -1 keeps the standard precision. Exact integers and fractions are not altered by rounding."}}}}},
                {"required", json::array({"expression"})}};
}

json tool_calculate(const json & args) {
    const std::string expression = json_get_str(args, "expression");
    if (expression.empty()) {
        return json{{"content", json::array({text_part("expression is required")})}, {"isError", true}};
    }
    const std::string unit = json_get_str(args, "angle_unit", "rad");
    const std::string form = json_get_str(args, "result_form", "both");
    const int decimal_places = json_get_int(args, "decimal_places", -1);
    math_engine::result r = math_engine::calculate(expression, unit, form, decimal_places);
    json out = ok_text(r.text);
    if (!r.ok) {
        out["isError"] = true;
    }
    return out;
}

// ===========================================================================
// tool catalog
// ===========================================================================

struct tool_entry {
    const char * name;
    const char * title;
    const char * description;
    json (*schema)();
    json (*fn)(const json &);
    bool needs_input;
};

json schema_system_info()  { return json{{"type", "object"}, {"properties", json::object()}}; }
json schema_list_windows() { return json{{"type", "object"}, {"properties", json::object()}}; }
json schema_focus_window() {
    return json{{"type", "object"},
                {"properties", {{"title", {{"type", "string"}, {"description", "Substring of the window title (case-insensitive)."}}}}},
                {"required", json::array({"title"})}};
}
json schema_launch_app() {
    return json{{"type", "object"},
                {"properties", {
                    {"app", {{"type", "string"}, {"description", "Executable, Start Menu app name or document path to open."}}},
                    {"args", {{"type", "string"}, {"description", "Optional command line arguments."}}}}},
                {"required", json::array({"app"})}};
}
json schema_screenshot() {
    return json{{"type", "object"},
                {"properties", {
                    {"target", {{"type", "string"}, {"enum", json::array({"screen", "primary", "all", "window", "region"})},
                                {"description", "What to capture; defaults to the primary screen."}}},
                    {"window", {{"type", "string"}, {"description", "Window title substring when target is \"window\"."}}},
                    {"x", {{"type", "integer"}}}, {"y", {{"type", "integer"}}},
                    {"width", {{"type", "integer"}}}, {"height", {{"type", "integer"}}},
                    {"max_width", {{"type", "integer"}, {"description", "Downscale so the image is at most this wide (default 1280)."}}}}}};
}
json schema_click() {
    return json{{"type", "object"},
                {"properties", {
                    {"x", {{"type", "integer"}, {"description", "Screen x coordinate; omitted means the current position."}}},
                    {"y", {{"type", "integer"}}},
                    {"button", {{"type", "string"}, {"enum", json::array({"left", "right", "middle"})}}},
                    {"count", {{"type", "integer"}, {"description", "1 = single click, 2 = double click."}}}}}};
}
json schema_move() {
    return json{{"type", "object"},
                {"properties", {{"x", {{"type", "integer"}}}, {"y", {{"type", "integer"}}}}},
                {"required", json::array({"x", "y"})}};
}
json schema_scroll() {
    return json{{"type", "object"},
                {"properties", {
                    {"delta", {{"type", "integer"}, {"description", "Wheel notches; positive scrolls up."}}},
                    {"x", {{"type", "integer"}}}, {"y", {{"type", "integer"}}}}},
                {"required", json::array({"delta"})}};
}
json schema_type_text() {
    return json{{"type", "object"},
                {"properties", {
                    {"text", {{"type", "string"}, {"description", "Text to type into the focused window."}}},
                    {"interval_ms", {{"type", "integer"}}},
                    {"max_chars", {{"type", "integer"}, {"description", "Safety cap, default 4000."}}}}},
                {"required", json::array({"text"})}};
}
json schema_press_keys() {
    return json{{"type", "object"},
                {"properties", {
                    {"keys", {{"type", "string"}, {"description", "Combo such as \"ctrl+shift+s\", \"enter\" or \"alt+f4,left\"."}}},
                    {"repeat", {{"type", "integer"}}}}},
                {"required", json::array({"keys"})}};
}
json schema_clipboard_read()  { return json{{"type", "object"}, {"properties", json::object()}}; }
json schema_clipboard_write() {
    return json{{"type", "object"},
                {"properties", {{"text", {{"type", "string"}}}}},
                {"required", json::array({"text"})}};
}
json schema_shell() {
    return json{{"type", "object"},
                {"properties", {
                    {"command", {{"type", "string"}, {"description", "Command line to run."}}},
                    {"shell", {{"type", "string"}, {"enum", json::array({"powershell", "cmd"})}}},
                    {"cwd", {{"type", "string"}}},
                    {"timeout_seconds", {{"type", "integer"}, {"description", "Default 60, capped at 300."}}}}},
                {"required", json::array({"command"})}};
}
json schema_read_file() {
    return json{{"type", "object"},
                {"properties", {
                    {"path", {{"type", "string"}}},
                    {"offset", {{"type", "integer"}}},
                    {"max_bytes", {{"type", "integer"}, {"description", "Default 65536, capped at 262144."}}}}},
                {"required", json::array({"path"})}};
}
json schema_write_file() {
    return json{{"type", "object"},
                {"properties", {
                    {"path", {{"type", "string"}}},
                    {"content", {{"type", "string"}}},
                    {"append", {{"type", "boolean"}}}}},
                {"required", json::array({"path", "content"})}};
}
json schema_list_dir() {
    return json{{"type", "object"},
                {"properties", {
                    {"path", {{"type", "string"}}},
                    {"recursive", {{"type", "boolean"}}},
                    {"limit", {{"type", "integer"}}}}}};
}
json schema_list_processes() {
    return json{{"type", "object"},
                {"properties", {
                    {"filter", {{"type", "string"}, {"description", "Case-insensitive exe name filter."}}},
                    {"limit", {{"type", "integer"}}}}}};
}
json schema_wait() {
    return json{{"type", "object"},
                {"properties", {{"milliseconds", {{"type", "integer"}}}, {"seconds", {{"type", "integer"}}}}}};
}

#ifdef _WIN32
json tool_move(const json &);   // fwd decls for the entries below
json tool_click(const json &);
json tool_scroll(const json &);
json tool_type_text(const json &);
json tool_press_keys(const json &);
json tool_clipboard_read(const json &);
json tool_clipboard_write(const json &);
#endif

const std::vector<tool_entry> & catalog() {
    static const std::vector<tool_entry> tools = {
        {"calculate", "Calculate",
         "Calculator for arithmetic, fractions, powers, roots, logarithms, trigonometry (rad/deg), "
         "algebra (simplify/expand/factor) and equations/systems. Use this for all math instead of mental arithmetic. "
         "result_form='exact' keeps radicals/pi/e; decimal_places=N rounds decimal approximations to N places. "
         "See the expression schema for syntax and examples.",
         schema_calculate, tool_calculate, false},
        {"system_info", "System Info",
         "Report OS version, architecture, user, elevation, monitors, drives and the working directory.",
         schema_system_info, tool_system_info, false},
        {"list_windows", "List Windows",
         "List visible top-level windows with title, class, pid, rectangle and state.",
         schema_list_windows, tool_list_windows, false},
        {"focus_window", "Focus Window",
         "Bring the first visible window whose title contains the given text to the foreground.",
         schema_focus_window, tool_focus_window, false},
        {"launch_app", "Launch App",
         "Open an application, Start Menu entry or document through the shell.",
         schema_launch_app, tool_launch_app, false},
#ifdef _WIN32
        {"screenshot", "Screenshot",
         "Capture the screen, a window or a region as a PNG image (downscaled by default).",
         schema_screenshot, tool_screenshot, false},
        {"click", "Click",
         "Move the mouse to (x, y) and click the left, right or middle button.",
         schema_click, tool_click, true},
        {"move", "Move Mouse",
         "Move the mouse pointer to absolute screen coordinates.",
         schema_move, tool_move, true},
        {"scroll", "Scroll",
         "Scroll the mouse wheel at (x, y) by the given number of notches.",
         schema_scroll, tool_scroll, true},
        {"type_text", "Type Text",
         "Type unicode text into the focused window.",
         schema_type_text, tool_type_text, true},
        {"press_keys", "Press Keys",
         "Send a key combination such as ctrl+shift+s or enter.",
         schema_press_keys, tool_press_keys, true},
        {"clipboard_read", "Read Clipboard",
         "Return the current clipboard text.",
         schema_clipboard_read, tool_clipboard_read, false},
        {"clipboard_write", "Write Clipboard",
         "Replace the clipboard with the given text.",
         schema_clipboard_write, tool_clipboard_write, true},
#endif
        {"shell", "Shell Command",
         "Run a PowerShell (or cmd) command and return its combined output; dangerous commands are refused.",
         schema_shell, tool_shell, false},
        {"read_file", "Read File",
         "Read a UTF-8 text file (offset and max_bytes supported).",
         schema_read_file, tool_read_file, false},
        {"write_file", "Write File",
         "Write or append UTF-8 text; writes under the Windows directory are refused.",
         schema_write_file, tool_write_file, true},
        {"list_dir", "List Directory",
         "List directory entries (optionally one level of subdirectories).",
         schema_list_dir, tool_list_dir, false},
        {"list_processes", "List Processes",
         "List running processes, optionally filtered by executable name.",
         schema_list_processes, tool_list_processes, false},
        {"wait", "Wait",
         "Pause for the given number of milliseconds (max 120000).",
         schema_wait, tool_wait, false},
    };
    return tools;
}

const tool_entry * find_entry(const std::string & name) {
    for (const auto & t : catalog()) {
        if (name == t.name) {
            return &t;
        }
    }
    return nullptr;
}

} // namespace

// ===========================================================================
// public API
// ===========================================================================

void configure(const options & opts) {
    std::lock_guard<std::mutex> lock(g_opt_mutex);
    g_opt = opts;
    g_opt.max_screenshot_width = std::max(160, std::min(g_opt.max_screenshot_width, 4096));
}

options current_options() {
    return get_opt();
}

std::string server_name() {
    return kServerName;
}

std::string version() {
    return kVersion;
}

bool platform_supported() {
    return true;
}

std::vector<std::string> tool_names() {
    std::vector<std::string> names;
    for (const auto & t : catalog()) {
        names.push_back(t.name);
    }
    return names;
}

std::string tools_list_json() {
    const std::string prefix = get_opt().tool_prefix;
    json tools = json::array();
    for (const auto & t : catalog()) {
        tools.push_back(json{
            {"name", prefix + t.name},
            {"title", t.title},
            {"description", t.description},
            {"inputSchema", t.schema()},
            {"annotations", json{
                {"title", t.title},
                {"readOnlyHint", !t.needs_input},
                {"destructiveHint", t.needs_input},
            }},
        });
    }
    return json{{"tools", tools}}.dump();
}

std::string call_tool_json(const std::string & name, const std::string & arguments_json) {
    const std::string prefix = get_opt().tool_prefix;
    const std::string bare = (!prefix.empty() && name.rfind(prefix, 0) == 0) ? name.substr(prefix.size()) : name;
    const tool_entry * entry = find_entry(bare);
    json reply;
    if (!entry) {
        log_call(name, arguments_json, "unknown-tool");
        return json{{"content", json::array({text_part("unknown tool \"" + name + "\"")})},
                    {"isError", true}}.dump();
    }

    json args = json::object();
    if (!arguments_json.empty()) {
        try {
            args = json::parse(arguments_json);
        } catch (const std::exception & e) {
            log_call(name, arguments_json, std::string("bad-args: ") + e.what());
            return json{{"content", json::array({text_part(std::string("invalid arguments JSON: ") + e.what())})},
                        {"isError", true}}.dump();
        }
        if (!args.is_object()) {
            args = json::object();
        }
    }

    try {
        reply = entry->fn(args);
        log_call(name, args.dump(), "ok");
    } catch (const std::exception & e) {
        log_call(name, args.dump(), std::string("error: ") + e.what());
        reply = json{{"content", json::array({text_part(e.what())})}, {"isError", true}};
    } catch (...) {
        log_call(name, args.dump(), "error: unknown");
        reply = json{{"content", json::array({text_part("tool failed with an unknown error")})}, {"isError", true}};
    }
    return reply.dump();
}

std::string handle_message(const std::string & request_json) {
    json req;
    try {
        req = json::parse(request_json);
    } catch (const std::exception & e) {
        return json{{"jsonrpc", "2.0"}, {"id", nullptr},
                    {"error", {{"code", -32700}, {"message", std::string("parse error: ") + e.what()}}}}.dump();
    }

    if (!req.is_object()) {
        return json{{"jsonrpc", "2.0"}, {"id", nullptr},
                    {"error", {{"code", -32600}, {"message", "invalid request"}}}}.dump();
    }

    const bool has_id = req.contains("id") && !req["id"].is_null();
    const json id = has_id ? req["id"] : json(nullptr);
    const std::string method = json_get_str(req, "method");

    auto reply = [&](json result) {
        return json{{"jsonrpc", "2.0"}, {"id", id}, {"result", std::move(result)}}.dump();
    };
    auto reply_error = [&](int code, const std::string & message) {
        return json{{"jsonrpc", "2.0"}, {"id", id}, {"error", {{"code", code}, {"message", message}}}}.dump();
    };

    if (method.empty()) {
        // a response from the peer, not a request
        return std::string();
    }

    if (!has_id) {
        // notifications (notifications/initialized, notifications/cancelled, ...)
        if (method == "notifications/cancelled") {
            log_call("cancelled", "", "notification");
        }
        return std::string();
    }

    if (method == "initialize") {
        std::string version_ = kProtocolDefault;
        if (req.contains("params") && req["params"].is_object()) {
            const json & p = req["params"];
            const std::string requested = json_get_str(p, "protocolVersion");
            if (requested == "2024-11-05" || requested == "2025-03-26" || requested == "2025-06-18") {
                version_ = requested;
            }
        }
        return reply(json{
            {"protocolVersion", version_},
            {"capabilities", json{
                {"tools", json{{"listChanged", false}}},
                {"resources", json{{"listChanged", false}}},
                {"prompts", json{{"listChanged", false}}},
                {"logging", json::object()},
            }},
            {"serverInfo", json{{"name", kServerName}, {"title", "Lumina Windows Tools"}, {"version", kVersion}}},
            {"instructions",
             "Native Windows desktop tools provided by Lumina-Engine. "
             "Use screenshot before clicking so coordinates come from the live screen. "
             "Destructive system commands require explicit user consent. "
             "For any arithmetic, algebra or equation, call the calculate tool with a clear expression; "
             "do not compute in your head. Use result_form='exact' to keep roots/pi/e exact, or set decimal_places=3 "
             "to round decimal approximations to three places."},
        });
    }
    if (method == "ping") {
        return reply(json::object());
    }
    if (method == "tools/list") {
        return reply(json::parse(tools_list_json()));
    }
    if (method == "tools/call") {
        std::string name;
        std::string args = "{}";
        if (req.contains("params") && req["params"].is_object()) {
            const json & p = req["params"];
            name = json_get_str(p, "name");
            if (p.contains("arguments")) {
                args = p["arguments"].is_string() ? p["arguments"].get<std::string>() : p["arguments"].dump();
            }
        }
        if (name.empty()) {
            return reply_error(-32602, "params.name is required");
        }
        return reply(json::parse(call_tool_json(name, args)));
    }
    if (method == "resources/list") {
        return reply(json{{"resources", json::array()}});
    }
    if (method == "resources/templates/list") {
        return reply(json{{"resourceTemplates", json::array()}});
    }
    if (method == "prompts/list") {
        return reply(json{{"prompts", json::array()}});
    }
    if (method == "logging/setLevel") {
        return reply(json::object());
    }
    if (method == "completion/complete") {
        return reply(json{{"completion", json{{"values", json::array()}}}});
    }

    return reply_error(-32601, "method not found: " + method);
}

} // namespace mcp_win
