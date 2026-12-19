#pragma once

#include "common.h"

#include "cli-client.h"
#include "cli-server.h"

#include "json.h"

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <fstream>

using json = common_json;

struct cli_timings {
    double prompt_per_second    = 0.0;
    double predicted_per_second = 0.0;
    // Build 40: raw token counters, used to detect a nearly full context window
    int prompt_n    = 0;
    int cache_n     = 0;
    int predicted_n = 0;

    // tokens currently held by the context after this generation
    int context_tokens() const {
        return prompt_n + cache_n + predicted_n;
    }
};

struct cli_context_impl;

struct cli_context {
    common_params params;

    cli_client client;                // always initialized
    std::optional<cli_server> server; // only set when no --server-base is given

    // properties of the connected server
    // will be populated by fetch_server_props()
    std::string model_name;
    std::string model_ftype;
    std::string build_info;
    bool has_vision = false;
    bool has_audio  = false;
    bool has_video  = false;

    std::optional<std::ofstream> output_file;

    // Build 40: context size per slot (0 = unknown) and compaction bookkeeping
    int n_ctx         = 0;
    int compact_count = 0;

    // Build 41: skills loaded by the server (--skill), name + description
    std::vector<std::pair<std::string, std::string>> skills;

    cli_context(const common_params & params);
    ~cli_context();

    // connect to --server-base or spawn a local llama-server child;
    // argc/argv are needed to forward the server-relevant args to the child
    bool init();

    // run the interactive chat loop, returns the process exit code
    int run();

    // stop the local server child (if any)
    void shutdown();

    // set by the SIGINT handler; cleared once the interrupt has been handled
    static std::atomic<bool> & interrupted();

private:
    int last_context_tokens = 0;     // tokens reported by the last generation
    bool last_error_context = false; // the last request overflowed the context

    struct generated_content {
        std::string reasoning;
        std::string content;
        json tool_calls = json::array(); // Build 37: MCP tool calls emitted by the model
    };
    bool generate_completion(generated_content & content_out, cli_timings & timings);
    void fetch_server_props();
    void fetch_tool_catalog();
    void fetch_skill_catalog();
    // prints each call, runs it through POST /tools and appends the tool result
    // messages; returns false when a call failed and the turn should be abandoned
    bool run_tool_calls(const json & tool_calls);
    void add_system_prompt();
    void push_user_message(const std::string & text);

    // Build 42: background KV-cache prefill for the next turn
    // (runs while the user is reading the reply / typing the next prompt)
    void start_kv_prefill();
    void join_kv_prefill();

    // Build 40: automatic context compaction
    // summarize the older half of the history, keep the recent turns verbatim
    // force = manual /compact, which compacts even a short history
    bool compact_context(int used_tokens, bool force = false);
    // one summarization round-trip against the connected server
    std::string summarize(const std::string & transcript);
    // exact count via /tokenize, rough estimate when the endpoint is unavailable
    int estimate_tokens(const std::string & text);

    // check if server have multiple models (router mode)
    // if yes, list them then ask; do nothing otherwise
    bool list_and_ask_models();

    // read a file and stage it as a multimodal content part; type is one of
    // "image", "audio", "video"; returns false if the file cannot be read
    bool stage_media_file(const std::string & fname, const std::string & type);

    // no-op if output file is not set
    void write_output_file(const std::string & content);

    std::unique_ptr<cli_context_impl> impl;
};
