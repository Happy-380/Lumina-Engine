#include "cli-context.h"
#include "cli-ui.h"

#include "arg.h"
#include "build-info.h"
#include "base64.hpp"
#include "log.h"
#include "console.h"
#include "json.h"
#include "skills.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <thread>

using json = common_json;

struct cli_context_impl {
    json messages      = json::array();
    json pending_media = json::array(); // staged multimodal content parts
    json tools         = json::array(); // tool definitions fetched from /tools (empty = tools off)
    std::set<std::string> loaded_skills; // Build 41: skills already sent to the model
    std::thread kv_prefill;             // Build 42: background KV-cache prefill
};

cli_context::cli_context(const common_params & params) : params(params), impl(new cli_context_impl()) {}

cli_context::~cli_context() {
    shutdown();
}

std::atomic<bool> & cli_context::interrupted() {
    static std::atomic<bool> flag = false;
    return flag;
}

static bool should_stop() {
    return cli_context::interrupted().load();
}

static constexpr size_t FILE_GLOB_MAX_RESULTS = 100;

// number of values an arg consumes on the command line
static int arg_num_values(const common_arg & opt) {
    if (opt.value_hint_2 != nullptr) {
        return 2;
    }
    if (opt.value_hint != nullptr) {
        return 1;
    }
    return 0;
}

static std::string format_error_message(const json & err) {
    if (err.contains("error") && err.at("error").is_object()) {
        const auto & e = err.at("error");
        if (e.contains("message") && e.at("message").is_string()) {
            return e.at("message").get<std::string>();
        }
    }
    return err.dump();
}

// err is the raw response body of a failed request; it may or may not be JSON
static std::string format_error_message(const std::string & err) {
    json parsed = json::parse_no_throw(err);
    if (!parsed.is_discarded()) {
        return format_error_message(parsed);
    }
    return err;
}

static std::string media_type_from_ext(const std::string & fname) {
    std::string ext = std::filesystem::path(fname).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    if (ext == ".wav" || ext == ".mp3") {
        return "audio";
    }
    if (ext == ".mp4" || ext == ".avi" || ext == ".mkv" || ext == ".mov" || ext == ".webm") {
        return "video";
    }
    return "image";
}

bool cli_context::init() {
    ui::init(params);

    std::optional<ui::spinner> spinner;

    bool use_external_server = !params.server_base.empty();
    if (use_external_server) {
        std::string base = params.server_base;
        while (!base.empty() && base.back() == '/') {
            base.pop_back();
        }
        client.server_base = base;

        spinner.emplace("Connecting to server at " + base);
    } else {
        if (params.model.path.empty() && params.model.url.empty() &&
                params.model.hf_repo.empty() && params.model.docker_repo.empty()) {
            ui::show_error(
                "no model specified",
                "use -m <file.gguf> or -hf <user/repo> to run a local model,\n"
                "or --server-base <url> to connect to a running llama-server"
            );
            return false;
        }

        spinner.emplace("\n\nLoading model...");

        server.emplace();
        if (!server->start(params)) {
            ui::show_error("server start failed");
            return false;
        }
        if (!server->wait_ready(should_stop)) {
            if (!should_stop()) {
                ui::show_error("the server exited before becoming ready");
            }
            return false;
        }
        client.server_base = server->address();
    }

    // for --server-base this is the main availability check; for a spawned
    // server it is a cheap sanity check on top of the ready signal
    auto is_aborted = [this]() {
        return should_stop() || (server && !server->alive());
    };
    bool healthy = false;
    try {
        healthy = client.wait_health(is_aborted);
    } catch (const std::exception & e) {
        client.last_error = e.what();
    }
    if (!healthy) {
        if (!should_stop()) {
            ui::show_error(client.last_error);
        }
        return false;
    }

    if (use_external_server) {
        spinner.reset();
        try {
            if (!list_and_ask_models()) {
                return false;
            }
        } catch (const common_json_error & e) {
            ui::show_error(e.what());
            ui::show_message("This might be caused by an incorrect server-base endpoint URL");
            return false;
        } catch (const std::exception & e) {
            ui::show_error(e.what());
            return false;
        }

        // restore the spinner for the next step
        spinner.emplace("Waiting for server...");
    }

    fetch_server_props();

    // Build 37: --mcp turns the chat loop into a (small) agent loop
    // Build 41: --skill adds the server's "skill" tool, so the same loop applies
    if (params.win_tools || params.skill) {
        fetch_tool_catalog();
    }
    if (params.skill) {
        // Build 42: mirror the server-side directory bootstrap for --server-base
        // setups (the local server thread already does this itself).
        common_skills_ensure_lumina_dir();
        fetch_skill_catalog();
    }

    if (!params.out_file.empty()) {
        output_file.emplace(params.out_file);
        if (!output_file->is_open()) {
            ui::show_error(string_format("failed to open output file '%s'", params.out_file.c_str()));
            return false;
        }
    }

    return true;
}

void cli_context::fetch_server_props() {
    try {
        json props = json::parse(client.get("/props"));
        model_name = props.value("model_alias", "");
        if (model_name.empty()) {
            const std::string path = props.value("model_path", "");
            if (!path.empty()) {
                model_name = std::filesystem::path(path).filename().string();
            }
        }
        model_ftype = props.value("model_ftype", "");
        build_info = props.value("build_info", "");
        // Build 40: context window per slot, the trigger for automatic compaction
        if (props.contains("default_generation_settings") && props.at("default_generation_settings").is_object()) {
            n_ctx = props.at("default_generation_settings").value("n_ctx", 0);
        }
        if (props.contains("modalities") && props.at("modalities").is_object()) {
            const auto & modalities = props.at("modalities");
            has_vision = modalities.value("vision", false);
            has_audio  = modalities.value("audio", false);
            has_video  = modalities.value("video", false);
        }
    } catch (const std::exception & e) {
        // /props can be disabled on remote servers; not fatal
        LOG_DBG("failed to fetch /props: %s\n", e.what());
    }
}

bool cli_context::list_and_ask_models() {
    json resp = json::parse(client.get("/v1/models"));
    if (!resp.contains("data") || !resp.at("data").is_array()) {
        throw std::runtime_error("invalid response from /v1/models");
    }
    std::vector<std::string> models;
    std::vector<std::string> models_display;
    for (const auto & m : resp.at("data")) {
        if (!m.contains("id") || !m.at("id").is_string()) {
            continue;
        }
        std::string name = m.at("id").get<std::string>();
        std::string display = name;
        if (m.contains("aliases") && m.at("aliases").is_array()) {
            std::vector<std::string> aliases;
            for (const auto & a : m.at("aliases")) {
                if (a.is_string()) {
                    aliases.push_back(a.get<std::string>());
                }
            }
            if (!aliases.empty()) {
                display += " (" + string_join(aliases, ", ") + ")";
            }
        }
        models.push_back(name);
        models_display.push_back(display);
    }

    // only one model: use it without asking
    if (models.size() == 1) {
        model_name = models[0];
        client.model = model_name;
        return true;
    }

    std::string message = "\nAvailable models:";
    for (size_t i = 0; i < models_display.size(); ++i) {
        message += "\n  " + std::to_string(i + 1) + ". " + models_display[i];
    }
    message += "\n";
    ui::show_message(message);
    std::string selection;
    while (selection.empty()) {
        if (should_stop()) {
            return false;
        }
        ui::user_turn user_turn;
        selection = user_turn.read_input(false, "Select model by number: ");
        if (selection.empty()) {
            // an empty read is EOF (stdin closed) - do not spin forever on it
            return false;
        }
        try {
            size_t idx = std::stoul(selection);
            if (idx > 0 && idx <= models.size()) {
                model_name = models[idx - 1];
                client.model = model_name;
                ui::show_message("Selected model: " + model_name);
                break;
            }
        } catch (...) {
            // ignore
        }
        ui::show_error("Invalid selection. Please enter a valid number.");
        selection.clear();
        continue;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Build 40: context compaction
//
// When a conversation fills the context window (95% or more), the older half
// of the history is condensed into one summary by the model itself and the
// recent turns are kept verbatim. Nothing is deleted from the visible chat:
// only what is sent to the model changes, the same design used by Pi.
// ---------------------------------------------------------------------------

static const char * COMPACT_SYSTEM_PROMPT =
    "You compress conversation context. Summarize the transcript below so that another "
    "assistant can continue the work without the original messages. Keep every fact that "
    "matters: the user's goal and preferences, constraints, decisions and their reasons, "
    "file paths, commands, code identifiers, tool results, errors, the current state and "
    "open questions. Be dense and factual, drop small talk and repetition, never invent "
    "anything. Reply with the summary only, without a preamble.";

// visible text of a message (multimodal parts: text only, binary data is skipped)
static std::string json_content_text(const json & msg) {
    if (!msg.contains("content")) {
        return "";
    }
    const json & content = msg.at("content");
    if (content.is_string()) {
        return content.get<std::string>();
    }
    if (content.is_array()) {
        std::string out;
        for (size_t i = 0; i < content.size(); ++i) {
            const json & part = content.at(i);
            if (part.is_object() && part.contains("type") && part.contains("text")) {
                out += part.value("text", std::string());
            }
        }
        return out;
    }
    return "";
}

// cheap per-message estimate, used only to find the cut point
static int rough_tokens(const std::string & text) {
    return (int) (text.size() + 3) / 4;
}

// render messages into the transcript shape the summarizer expects
template <typename Fn>
static std::string flatten_messages(size_t n, Fn get) {
    std::string out;
    for (size_t i = 0; i < n; ++i) {
        const json & msg = get(i);
        std::string text = json_content_text(msg);
        if (text.empty()) {
            continue;
        }
        if (text.size() > 6000) {
            text = text.substr(0, 6000) + "\n[...truncated...]";
        }
        out += msg.value("role", std::string("user"));
        out += ": ";
        out += text;
        out += "\n\n";
    }
    return out;
}

// Build 40: recognises the server's context overflow error, both as parsed JSON
// and as the raw response body of a failed request
static bool is_context_overflow(const json & err) {
    if (!err.contains("error")) {
        return false;
    }
    const json & e = err.at("error");
    if (!e.is_object()) {
        return false;
    }
    if (e.contains("type") && e.at("type").is_string()) {
        if (e.at("type").get<std::string>() == "exceed_context_size_error") {
            return true;
        }
    }
    if (e.contains("message") && e.at("message").is_string()) {
        const std::string msg = e.at("message").get<std::string>();
        return msg.find("context size") != std::string::npos;
    }
    return false;
}

static bool is_context_overflow(const std::string & body) {
    return body.find("exceed_context_size_error") != std::string::npos ||
           body.find("exceeds the available context size") != std::string::npos;
}

int cli_context::estimate_tokens(const std::string & text) {
    if (text.empty()) {
        return 0;
    }
    try {
        json req = {{ "content", text }};
        json res = json::parse(client.post("/tokenize", req.dump()));
        if (res.contains("tokens") && res.at("tokens").is_array()) {
            return (int) res.at("tokens").size();
        }
    } catch (...) {
        // /tokenize is missing on some remote servers, the rough estimate is good enough
    }
    return rough_tokens(text);
}

std::string cli_context::summarize(const std::string & transcript) {
    json body = {
        { "messages", json::array({
            json {{ "role", "system" }, { "content", COMPACT_SYSTEM_PROMPT }},
            json {{ "role", "user"   }, { "content", transcript }},
        }) },
        { "stream",      false },
        { "temperature", 0.0 },
        // never ask for more output than the window can hold
        { "max_tokens",  std::max(128, std::min(1024, (n_ctx > 0 ? n_ctx : 8192) / 8)) },
    };
    if (!client.model.empty()) {
        body["model"] = client.model;
    }

    json res = json::parse(client.post("/v1/chat/completions", body.dump()));
    if (res.contains("error")) {
        throw std::runtime_error(format_error_message(res));
    }
    if (!res.contains("choices") || !res.at("choices").is_array() || res.at("choices").empty()) {
        throw std::runtime_error("invalid summarization response");
    }
    const json & choice = res.at("choices").at(0);
    if (!choice.contains("message")) {
        throw std::runtime_error("summarization response has no message");
    }
    std::string summary = json_content_text(choice.at("message"));
    if (summary.empty()) {
        throw std::runtime_error("the model returned an empty summary");
    }
    return summary;
}

bool cli_context::compact_context(int used_tokens, bool force) {
    const size_t n_msgs = impl->messages.size();
    size_t first = 0;
    if (n_msgs > 0 && impl->messages.at(0).value("role", std::string()) == "system") {
        first = 1;
    }
    if (n_msgs < first + 2) {
        ui::show_info("\n[nothing to compact yet]\n");
        return false;
    }

    const int window      = n_ctx > 0 ? n_ctx : 8192;
    // keep the last quarter of the window verbatim, between 256 and 20000 tokens
    const int keep_recent = std::max(256, std::min(20000, window / 4));

    std::vector<int> est(n_msgs, 0);
    for (size_t i = 0; i < n_msgs; ++i) {
        est[i] = rough_tokens(json_content_text(impl->messages.at(i))) + 4;
    }

    size_t cutoff = n_msgs;
    int kept = 0;
    while (cutoff > first) {
        const int t = est[cutoff - 1];
        if (kept + t > keep_recent && (n_msgs - cutoff) >= 2) {
            break;
        }
        kept += t;
        cutoff--;
    }
    // the kept window must start at a user turn, otherwise a tool result or an
    // assistant reply would lead the history without its question
    while (cutoff > first && impl->messages.at(cutoff).value("role", std::string()) != "user") {
        cutoff--;
    }
    if (cutoff <= first || cutoff >= n_msgs) {
        // a manual /compact still folds a short history, keeping the last exchange
        if (force && n_msgs - first > 2) {
            cutoff = n_msgs - 2;
            while (cutoff > first && impl->messages.at(cutoff).value("role", std::string()) != "user") {
                cutoff--;
            }
        }
        if (cutoff <= first || cutoff >= n_msgs) {
            ui::show_info("\n[nothing to compact yet]\n");
            return false;
        }
    }

    int before = used_tokens;
    // tokenize the current history once: it gives a real "before" size even when
    // the last request did not report timings (e.g. a manual /compact)
    const int history_tokens = estimate_tokens(flatten_messages(n_msgs - first, [&](size_t i) -> const json & {
        return impl->messages.at(first + i);
    }));
    before = std::max(before, history_tokens);

    ui::show_info("\n[compressing context...]\n");

    try {
        // summarize in chunks that comfortably fit the window, then merge the
        // chunk summaries until a single one remains (map-reduce over the history)
        const int chunk_budget = std::max(256, window / 2 - 256);
        std::vector<std::string> summaries;
        std::string chunk;
        int chunk_tokens = 0;

        for (size_t i = first; i < cutoff; ++i) {
            std::string text = json_content_text(impl->messages.at(i));
            if (text.empty()) {
                continue;
            }
            const size_t text_limit = std::max<size_t>(512, std::min<size_t>(6000, (size_t) chunk_budget * 4));
            if (text.size() > text_limit) {
                text = text.substr(0, text_limit) + "\n[...truncated...]";
            }
            std::string line = impl->messages.at(i).value("role", std::string("user"));
            line += ": ";
            line += text;
            line += "\n\n";

            const int t = rough_tokens(line);
            if (!chunk.empty() && chunk_tokens + t > chunk_budget) {
                summaries.push_back(summarize(chunk));
                chunk.clear();
                chunk_tokens = 0;
            }
            chunk += line;
            chunk_tokens += t;
        }
        if (!chunk.empty()) {
            summaries.push_back(summarize(chunk));
        }
        if (summaries.empty()) {
            throw std::runtime_error("there is no text to summarize");
        }

        while (summaries.size() > 1) {
            std::vector<std::string> merged;
            merged.reserve(summaries.size() / 2 + 1);
            for (size_t i = 0; i < summaries.size(); i += 2) {
                if (i + 1 < summaries.size()) {
                    merged.push_back(summarize(summaries[i] + "\n\n" + summaries[i + 1]));
                } else {
                    merged.push_back(summaries[i]);
                }
            }
            summaries.swap(merged);
        }

        // rebuild: system prompt + summary + the recent turns verbatim
        json rebuilt = json::array();
        if (first == 1) {
            rebuilt.push_back(impl->messages.at(0));
        }
        rebuilt.push_back({
            { "role",    "user" },
            { "content", "[Summary of the earlier conversation - older messages were compressed automatically to save context]\n\n" + summaries.front() },
        });
        for (size_t i = cutoff; i < n_msgs; ++i) {
            rebuilt.push_back(impl->messages.at(i));
        }

        const int after = estimate_tokens(flatten_messages(rebuilt.size(), [&](size_t i) -> const json & {
            return rebuilt.at(i);
        }));
        const int saved = std::max(0, before - after);

        impl->messages = std::move(rebuilt);
        compact_count++;
        last_context_tokens = after;

        ui::show_message(string_format(
            "\nDone, compressed %d tokens\nThis conversation has been compacted %d %s.\n",
            saved, compact_count, compact_count == 1 ? "time" : "times"));
        return true;
    } catch (const std::exception & e) {
        ui::show_error(string_format("context compaction failed: %s", e.what()));
        return false;
    }
}

void cli_context::fetch_tool_catalog() {
    try {
        json tools = json::parse(client.get("/tools"));
        if (!tools.is_array()) {
            return;
        }
        for (const auto & t : tools) {
            if (t.contains("definition")) {
                impl->tools.push_back(t.at("definition"));
            }
        }
        if (!impl->tools.empty()) {
            ui::show_info(string_format("\n[tools enabled: %d tool(s) from /tools]\n", (int) impl->tools.size()));
        }
    } catch (const std::exception & e) {
        // a server without tools answers 403 here; that is not fatal
        ui::show_info(string_format("\n[MCP tools unavailable: %s]\n", e.what()));
    }
}

void cli_context::fetch_skill_catalog() {
    try {
        json res = json::parse(client.get("/skills"));
        if (!res.contains("skills") || !res.at("skills").is_array()) {
            return;
        }
        for (const auto & s : res.at("skills")) {
            skills.emplace_back(s.value("name", std::string()), s.value("description", std::string()));
        }
        ui::show_info(string_format("\n[skills enabled: %d skill(s)]\n", (int) skills.size()));
    } catch (const std::exception & e) {
        // a server without --skill answers 403 here; that is not fatal
        ui::show_info(string_format("\n[skills unavailable: %s]\n", e.what()));
    }
}

// Build 42: background KV-cache prefill.
//
// Every chat template re-renders past assistant turns slightly differently from
// the tokens the model actually generated (for example Qwen3.5 only keeps the
// <think> header on the *last* assistant message), so a plain next-turn request
// loses the KV cache right at the previous answer and re-processes that whole
// answer before it can emit the first token. The WebUI hides this by pre-encoding
// after each response; the CLI now does the same, but with a dummy trailing user
// turn "." so the rendered prefix matches the next real request up to "user\n".
// The request runs in a background thread while the user reads/types, and is
// joined before the next real request so the two never compete for a slot.
void cli_context::join_kv_prefill() {
    if (impl->kv_prefill.joinable()) {
        impl->kv_prefill.join();
    }
}

void cli_context::start_kv_prefill() {
    join_kv_prefill();
    if (!params.preencode || impl->messages.size() < 2) {
        return;
    }

    json snapshot = impl->messages;
    snapshot.push_back({
        {"role",    "user"},
        {"content", "."},
    });

    json body = {
        {"messages",   std::move(snapshot)},
        {"stream",     false},
        {"n_predict",  0},
    };
    if (!client.model.empty()) {
        body["model"] = client.model;
    }
    if (!impl->tools.empty()) {
        body["tools"] = impl->tools;
    }

    cli_client pf_client = client;
    const std::string payload = body.dump();
    impl->kv_prefill = std::thread([pf_client, payload]() mutable {
        try {
            pf_client.post("/v1/chat/completions", payload);
        } catch (...) {
            // prefill is best-effort; a failure must never reach the user
        }
    });
}

// run every tool call the model asked for, print a one-line summary and append
// the results as ``role: tool`` messages so the next turn can use them
bool cli_context::run_tool_calls(const json & tool_calls) {
    for (const auto & call : tool_calls) {
        std::string name;
        std::string args = "{}";
        std::string id;
        try {
            id   = call.value("id", std::string());
            name = call.at("function").value("name", std::string());
            args = call.at("function").value("arguments", std::string("{}"));
        } catch (...) {
            continue;
        }
        if (name.empty()) {
            continue;
        }

        ui::show_info(string_format("\n[tool] %s(%s)\n", name.c_str(), args.c_str()));

        std::string result_text;
        try {
            json params_json = json::parse_no_throw(args);
            if (params_json.is_discarded()) {
                params_json = json::object();
            }

            // Build 41: a skill body is large; returning it twice would duplicate
            // a whole document in the history. Tell the model it is already there.
            bool skip_call = false;
            if (name == "skill") {
                const std::string skill_name = params_json.value("name", std::string());
                if (!skill_name.empty()) {
                    if (impl->loaded_skills.count(skill_name) > 0) {
                        result_text = string_format(
                            "The skill \"%s\" is already loaded earlier in this conversation. "
                            "Do not call this tool again; follow those instructions and answer the user.",
                            skill_name.c_str());
                        skip_call = true;
                    } else {
                        impl->loaded_skills.insert(skill_name);
                    }
                }
            }

            if (!skip_call) {
                json req = {
                    {"tool",   name},
                    {"params", std::move(params_json)},
                };
                json res = json::parse(client.post("/tools", req.dump()));
                if (res.contains("error")) {
                    result_text = "error: " + res.at("error").dump();
                } else if (res.contains("plain_text_response")) {
                    result_text = res.at("plain_text_response").get<std::string>();
                } else {
                    result_text = res.dump();
                }
            }
        } catch (const std::exception & e) {
            result_text = std::string("error: ") + e.what();
        }

        std::string preview = result_text;
        std::replace(preview.begin(), preview.end(), '\n', ' ');
        if (preview.size() > 200) {
            preview = preview.substr(0, 200) + "...";
        }
        ui::show_info("[tool result] " + preview + "\n");

        impl->messages.push_back({
            {"role",          "tool"},
            {"tool_call_id",  id.empty() ? std::string("call_0") : id},
            {"content",       result_text},
        });
    }
    return true;
}

void cli_context::add_system_prompt() {
    if (!params.system_prompt.empty()) {
        impl->messages.push_back({
            {"role",    "system"},
            {"content", params.system_prompt}
        });
    }
}

void cli_context::push_user_message(const std::string & text) {
    json content;
    if (impl->pending_media.empty()) {
        content = text;
    } else {
        // multimodal message: media parts first, then the text
        content = impl->pending_media;
        content.push_back({
            {"type", "text"},
            {"text", text}
        });
        impl->pending_media = json::array();
    }
    impl->messages.push_back({
        {"role",    "user"},
        {"content", content}
    });
}

bool cli_context::stage_media_file(const std::string & fname, const std::string & type) {
    std::ifstream file(fname, std::ios::binary);
    if (!file) {
        return false;
    }
    std::string data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    std::string encoded = base64::encode(data);

    if (type == "audio") {
        std::string ext = std::filesystem::path(fname).extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
        impl->pending_media.push_back({
            {"type", "input_audio"},
            {"input_audio", {
                {"data",   encoded},
                {"format", ext == ".mp3" ? "mp3" : "wav"}
            }}
        });
    } else if (type == "video") {
        impl->pending_media.push_back({
            {"type", "input_video"},
            {"input_video", {
                {"data", encoded}
            }}
        });
    } else {
        // the server detects the actual image type from the data
        impl->pending_media.push_back({
            {"type", "image_url"},
            {"image_url", {
                {"url", "data:image/unknown;base64," + encoded}
            }}
        });
    }
    return true;
}

void cli_context::write_output_file(const std::string & content) {
    if (output_file) {
        (*output_file) << content;
        output_file->flush();
    }
}

bool cli_context::generate_completion(generated_content & content_out, cli_timings & timings) {
    json body = {
        {"messages",          impl->messages},
        {"stream",            true},
        // in order to get timings even when we cancel mid-way
        {"timings_per_token", true},
    };
    if (!client.model.empty()) {
        body["model"] = client.model;
    }
    if (!impl->tools.empty()) {
        body["tools"] = impl->tools;
    }

    bool stream_error = false;
    last_error_context = false;

    ui::assistant_turn a;

    // streamed tool calls arrive as fragments: index/id once, then partial
    // function name and argument strings, so they are accumulated per index
    struct tool_acc {
        std::string id;
        std::string name;
        std::string args;
    };
    std::map<int, tool_acc> tool_accs;

    std::string err = client.post_sse("/v1/chat/completions", body.dump(), should_stop, [&](const std::string & payload) {
        json chunk = json::parse_no_throw(payload);
        if (chunk.is_discarded()) {
            return;
        }
        if (chunk.contains("error")) {
            stream_error = true;
            last_error_context = last_error_context || is_context_overflow(chunk);
            ui::show_error(format_error_message(chunk));
            return;
        }
        if (chunk.contains("timings")) {
            const auto & t = chunk.at("timings");
            timings.prompt_per_second    = t.value("prompt_per_second",    0.0);
            timings.predicted_per_second = t.value("predicted_per_second", 0.0);
            // Build 40: token counters, prompt_n + cache_n + predicted_n is the
            // number of tokens currently held by the context
            timings.prompt_n    = t.value("prompt_n",    0);
            timings.cache_n     = t.value("cache_n",     0);
            timings.predicted_n = t.value("predicted_n", 0);
        }
        if (!chunk.contains("choices") || !chunk.at("choices").is_array() || chunk.at("choices").empty()) {
            return;
        }
        const auto & choice = chunk.at("choices").at(0);
        if (!choice.contains("delta")) {
            return;
        }
        const auto & delta = choice.at("delta");
        if (delta.contains("reasoning_content") && delta.at("reasoning_content").is_string()) {
            const std::string text = delta.at("reasoning_content").get<std::string>();
            if (!text.empty()) {
                content_out.reasoning += text;
                a.push(ui::ASSISTANT_DISPLAY_MODE_REASONING, text);
            }
        }
        if (delta.contains("content") && delta.at("content").is_string()) {
            const std::string text = delta.at("content").get<std::string>();
            if (!text.empty()) {
                content_out.content += text;
                a.push(ui::ASSISTANT_DISPLAY_MODE_CONTENT, text);
            }
        }
        if (delta.contains("tool_calls") && delta.at("tool_calls").is_array()) {
            for (const auto & tc : delta.at("tool_calls")) {
                int index = 0;
                try {
                    index = tc.value("index", 0);
                } catch (...) {
                }
                auto & acc = tool_accs[index];
                try {
                    if (tc.contains("id") && tc.at("id").is_string()) {
                        acc.id = tc.at("id").get<std::string>();
                    }
                    if (tc.contains("function") && tc.at("function").is_object()) {
                        const auto & fn = tc.at("function");
                        if (fn.contains("name") && fn.at("name").is_string()) {
                            acc.name += fn.at("name").get<std::string>();
                        }
                        if (fn.contains("arguments") && fn.at("arguments").is_string()) {
                            acc.args += fn.at("arguments").get<std::string>();
                        }
                    }
                } catch (...) {
                }
            }
        }
    });

    cli_context::interrupted().store(false);

    for (const auto & entry : tool_accs) {
        const int index = entry.first;
        const auto & acc = entry.second;
        json call = {
            {"id",   acc.id.empty() ? std::string("call_") + std::to_string(index) : acc.id},
            {"type", "function"},
            {"function", {
                {"name",      acc.name},
                {"arguments", acc.args.empty() ? std::string("{}") : acc.args},
            }},
        };
        content_out.tool_calls.push_back(std::move(call));
    }

    // always close an open reasoning block, even if the stream was cut short or an error happened
    a.finish();

    if (!err.empty()) {
        last_error_context = last_error_context || is_context_overflow(err);
        ui::show_error(format_error_message(err));
        return false;
    }
    return !stream_error;
}

int cli_context::run() {
    add_system_prompt();

    std::string modalities = "text";
    if (has_vision) {
        modalities += ", vision";
    }
    if (has_audio) {
        modalities += ", audio";
    }
    if (has_video) {
        modalities += ", video";
    }

    std::string banner;
    banner += lumina_ascii_logo();
    banner += "\n";
    banner += "build      : " + build_info + "\n";
    banner += "GitHub     : " + std::string(lumina_project_github()) + "\n";
    banner += "Donate     : " + std::string(lumina_project_donate()) + "  (tip the developer / support development)\n";
    banner += "Bilibili   : " + std::string(lumina_developer_bilibili()) + "\n";
    banner += "model      : " + model_name + "\n";
    if (!model_ftype.empty()) {
        banner += "ftype      : " + model_ftype + "\n";
    }
    banner += "modalities : " + modalities + "\n";
    if (params.skill) {
        banner += "skills     : " + std::to_string(skills.size()) + " loaded\n";
    }
    if (!params.system_prompt.empty()) {
        banner += "using custom system prompt\n";
    }
    banner += "\n";
    banner += "available commands:\n";
    banner += "  /exit or Ctrl+C     stop or exit\n";
    banner += "  /regen              regenerate the last response\n";
    banner += "  /clear              clear the chat history\n";
    banner += "  /compact            compress the context now (automatic at 95% of the window)\n";
    if (params.skill) {
        banner += "  /skills             list the loaded skills\n";
    }
    banner += "  /read <file>        add a text file\n";
    banner += "  /glob <pattern>     add text files using globbing pattern\n";
    if (has_vision) {
        banner += "  /image <file>       add an image file\n";
    }
    if (has_audio) {
        banner += "  /audio <file>       add an audio file\n";
    }
    if (has_video) {
        banner += "  /video <file>       add a video file\n";
    }
    banner += "\n";

    ui::show_message(banner);

    // interactive loop
    std::string cur_msg;

    auto add_text_file = [&](const std::string & fname) -> bool {
        std::ifstream file(fname, std::ios::binary);
        if (!file) {
            ui::show_error(string_format("file does not exist or cannot be opened: '%s'", fname.c_str()));
            return false;
        }
        std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        cur_msg += "--- File: ";
        cur_msg += fname;
        cur_msg += " ---\n";
        cur_msg += content;
        ui::show_message(string_format("Loaded text from '%s'", fname.c_str()));
        return true;
    };

    while (true) {
        std::string buffer;
        {
            ui::user_turn user_turn;

            if (params.prompt.empty()) {
                buffer = user_turn.read_input(params.multiline_input);
            } else {
                // process input prompt from args
                for (auto & fname : params.image) {
                    if (!stage_media_file(fname, media_type_from_ext(fname))) {
                        ui::show_error(string_format("file does not exist or cannot be opened: '%s'", fname.c_str()));
                        break;
                    }
                    ui::show_message(string_format("Loaded media from '%s'", fname.c_str()));
                }
                buffer = params.prompt;
                user_turn.echo(buffer);
                params.prompt.clear(); // only use it once
            }
        }

        if (should_stop()) {
            cli_context::interrupted().store(false);
            break;
        }

        // a submitted line always ends with a newline, an empty read is EOF
        if (buffer.empty()) {
            break;
        }

        // Build 42: wait for the background KV prefill (started after the
        // previous reply) before handling the next input or request.
        join_kv_prefill();

        // remove trailing newline
        if (buffer.back() == '\n') {
            buffer.pop_back();
        }

        // skip empty messages
        if (buffer.empty()) {
            continue;
        }

        bool add_user_msg = true;

        // process commands
        if (string_starts_with(buffer, "/exit")) {
            break;
        } else if (string_starts_with(buffer, "/regen")) {
            if (impl->messages.size() >= 2) {
                size_t last_idx = impl->messages.size() - 1;
                impl->messages.erase(last_idx);
                add_user_msg = false;
            } else {
                ui::show_error("No message to regenerate.");
                continue;
            }
        } else if (string_starts_with(buffer, "/clear")) {
            impl->messages.clear();
            add_system_prompt();

            impl->pending_media = json::array();
            impl->loaded_skills.clear();
            compact_count = 0;
            last_context_tokens = 0;
            ui::show_message("Chat history cleared.");
            continue;
        } else if (string_starts_with(buffer, "/compact")) {
            compact_context(last_context_tokens, true);
            continue;
        } else if (string_starts_with(buffer, "/skills") && params.skill) {
            if (skills.empty()) {
                ui::show_message("No skills loaded. Start the server with --skill to enable them.");
            } else {
                std::string list = "Loaded skills:\n";
                for (const auto & skill : skills) {
                    list += "  " + skill.first + " - " + skill.second + "\n";
                }
                ui::show_message(list);
            }
            continue;
        } else if (
                (string_starts_with(buffer, "/image ") && has_vision) ||
                (string_starts_with(buffer, "/audio ") && has_audio) ||
                (string_starts_with(buffer, "/video ") && has_video)) {
            std::string type = buffer.substr(1, 5);
            // just in case (bad copy-paste for example), we strip all trailing/leading spaces
            std::string fname = string_strip(buffer.substr(7));
            if (!stage_media_file(fname, type)) {
                ui::show_error(string_format("file does not exist or cannot be opened: '%s'", fname.c_str()));
                continue;
            }
            ui::show_message(string_format("Loaded media from '%s'", fname.c_str()));
            write_output_file(string_format("User: Added media: %s\n", fname.c_str()));
            continue;
        } else if (string_starts_with(buffer, "/read ")) {
            std::string fname = string_strip(buffer.substr(6));
            add_text_file(fname);
            write_output_file(string_format("User: Added text file: %s\n", fname.c_str()));
            continue;
        } else if (string_starts_with(buffer, "/glob ")) {
            std::error_code ec;
            size_t count = 0;
            auto curdir = std::filesystem::current_path();
            std::string pattern = string_strip(buffer.substr(6));
            std::filesystem::path rel_path;

            auto startglob = pattern.find_first_of("![*?");
            if (startglob != std::string::npos && startglob != 0) {
                auto endpath = pattern.substr(0, startglob).find_last_of('/');
                if (endpath != std::string::npos) {
                    std::string rel_pattern = pattern.substr(0, endpath);
#if !defined(_WIN32)
                    if (string_starts_with(rel_pattern, '~')) {
                        const char * home = std::getenv("HOME");
                        if (home && home[0]) {
                            rel_pattern = home + rel_pattern.substr(1);
                        }
                    }
#endif
                    rel_path = rel_pattern;
                    pattern.erase(0, endpath + 1);
                    curdir /= rel_path;
                }
            }

            for (const auto & entry : std::filesystem::recursive_directory_iterator(curdir,
                    std::filesystem::directory_options::skip_permission_denied, ec)) {
                if (!entry.is_regular_file()) {
                    continue;
                }

                std::string rel = std::filesystem::relative(entry.path(), curdir, ec).string();
                if (ec) {
                    ec.clear();
                    continue;
                }
                std::replace(rel.begin(), rel.end(), '\\', '/');

                if (!glob_match(pattern, rel)) {
                    continue;
                }

                const std::string full_path = (curdir / rel).string();
                if (!add_text_file(full_path)) {
                    continue;
                }
                write_output_file(string_format("User: Added text file: %s\n", full_path.c_str()));

                if (++count >= FILE_GLOB_MAX_RESULTS) {
                    ui::show_error(string_format("Maximum number of globbed files allowed (%zu) reached.", FILE_GLOB_MAX_RESULTS));
                    break;
                }
            }
            continue;
        } else {
            // not a command
            cur_msg += buffer;
        }


        // generate response
        if (add_user_msg) {
            push_user_message(cur_msg);
            write_output_file(string_format("User:\n%s\n\n", cur_msg.c_str()));
            cur_msg.clear();
        }

        cli_timings timings;
        generated_content content;
        bool generated = generate_completion(content, timings);

        // Build 40: a request can overflow even before the 95% check sees it (for
        // example after a huge paste). Compact and retry once, but only when the
        // history - not one oversized message - is what filled the window.
        if (!generated && last_error_context && n_ctx > 0 && impl->messages.size() >= 4) {
            const int last_msg_tokens = rough_tokens(json_content_text(impl->messages.back()));
            if (last_msg_tokens < n_ctx / 2 && compact_context(n_ctx)) {
                timings = cli_timings{};
                content = generated_content{};
                generated = generate_completion(content, timings);
            }
        }

        // Build 37: with --mcp, keep going while the model asks for tools. Each
        // round records the assistant turn that requested them, runs the calls
        // through POST /tools and appends the results, then asks the model again.
        if (!impl->tools.empty()) {
            constexpr int MAX_TOOL_ROUNDS = 8;
            int rounds = 0;
            while (generated && !content.tool_calls.empty() && rounds < MAX_TOOL_ROUNDS) {
                rounds++;

                json assistant_msg = {
                    {"role",    "assistant"},
                    {"content", content.content}
                };
                if (!content.reasoning.empty()) {
                    assistant_msg["reasoning_content"] = content.reasoning;
                }
                assistant_msg["tool_calls"] = content.tool_calls;
                impl->messages.push_back(std::move(assistant_msg));

                if (output_file) {
                    write_output_file("Assistant: [tool calls]\n");
                }

                run_tool_calls(content.tool_calls);

                timings = cli_timings{};
                content = generated_content{};
                generated = generate_completion(content, timings);

                // Build 41: tool results (skill bodies in particular) can overflow
                // the window mid-loop; compact and retry once before giving up.
                if (!generated && last_error_context && n_ctx > 0) {
                    if (compact_context(n_ctx)) {
                        timings = cli_timings{};
                        content = generated_content{};
                        generated = generate_completion(content, timings);
                    }
                }
            }
            if (rounds >= MAX_TOOL_ROUNDS) {
                ui::show_info(string_format("\n[tool loop stopped after %d rounds]\n", MAX_TOOL_ROUNDS));
            }
        }

        // An empty assistant turn must never enter the history: the next request would then
        // carry a dangling "assistant with no content" message, which makes many models
        // (notably MoE ones with a strict chat template) answer with a single bogus token
        // such as "None" for every following turn.
        const bool empty_reply = content.content.empty() && content.reasoning.empty();

        if (generated && !empty_reply) {
            json assistant_msg = {
                {"role",    "assistant"},
                {"content", content.content}
            };
            if (!content.reasoning.empty()) {
                assistant_msg["reasoning_content"] = content.reasoning;
            }
            impl->messages.push_back(std::move(assistant_msg));

            if (output_file) {
                std::string out_content = "Assistant:\n";
                if (!content.reasoning.empty()) {
                    out_content += "[Start thinking]\n\n";
                    out_content += content.reasoning;
                    out_content += "[End thinking]\n\n";
                }
                out_content += content.content;
                if (!out_content.empty() && out_content.back() != '\n') {
                    out_content += "\n";
                }
                out_content += "\n";
                write_output_file(out_content);
            }
        } else if (empty_reply) {
            ui::show_info("\n[empty response: nothing was added to the chat history]");
        }

        if (params.show_timings) {
            ui::show_info(string_format(
                "\n[ Prompt: %.1f t/s | Generation: %.1f t/s ]",
                timings.prompt_per_second,
                timings.predicted_per_second
            ));
        }

        // Build 40: the window is nearly full, compact before the next turn
        last_context_tokens = timings.context_tokens();
        if (n_ctx > 0 && last_context_tokens > 0 && last_context_tokens * 100 >= n_ctx * 95) {
            compact_context(last_context_tokens);
        }

        if (params.single_turn) {
            break;
        }

        // Build 42: warm the KV cache for the next turn while the user types
        start_kv_prefill();
    }

    ui::show_message("\n\nExiting...");

    return 0;
}

void cli_context::shutdown() {
    join_kv_prefill();
    if (server) {
        server->stop();
        server.reset();
    }
    if (output_file) {
        output_file->close();
        output_file.reset();
    }
}
