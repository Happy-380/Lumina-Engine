#!/usr/bin/env python
"""End-to-end test: the model calls the native desktop tools (Build 37).

Flow (same as the WebUI):
  1. GET  /tools                 -> tool catalog (win_* = native desktop tools)
  2. POST /v1/chat/completions   -> model emits tool_calls
  3. POST /tools                 -> execute the call in-process
  4. POST /v1/chat/completions   -> model answers using the tool result
  5. POST /mcp                   -> MCP JSON-RPC handshake against the same tools

usage: python bench/test_mcp_win.py [--host 127.0.0.1:8098] [--lora-scale]
"""
import argparse
import json
import sys
import urllib.request

TOOL_PICK = {"win_system_info", "win_list_windows", "win_read_file", "win_shell", "win_screenshot"}


def post(url, body, timeout=600):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8")


def get(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8")


def chat_once(base, messages, tools, max_tokens=1600):
    body = {"messages": messages, "tools": tools, "temperature": 0, "max_tokens": max_tokens}
    status, text = post(f"{base}/v1/chat/completions", body)
    return json.loads(text)["choices"][0]["message"]


def first_call(base, tools, prompt):
    """Ask once; a 0.8B model sometimes burns the whole budget on reasoning, so
    retry with a larger budget and an explicit "use the tool" system message."""
    attempts = [
        ([{"role": "user", "content": prompt}], 1600),
        ([{"role": "system", "content": "Call the provided tool to get real data. Do not guess."},
          {"role": "user", "content": prompt}], 2400),
    ]
    for messages, budget in attempts:
        msg = chat_once(base, messages, tools, budget)
        if msg.get("tool_calls"):
            return msg
        print(f"  (no tool call at max_tokens={budget}, retrying)")
    return msg


def run_case(base, tools, prompt, label):
    print(f"\n=== {label}\nuser: {prompt}")
    msg = first_call(base, tools, prompt)
    calls = msg.get("tool_calls") or []
    print("assistant content:", (msg.get("content") or "").strip()[:200])
    if not calls:
        print("RESULT: no tool call")
        return False
    for call in calls:
        fn = call["function"]["name"]
        args = json.loads(call["function"]["arguments"] or "{}")
        print(f"tool_call: {fn}({json.dumps(args, ensure_ascii=False)[:160]})")
        status, text = post(f"{base}/tools", {"tool": fn, "params": args})
        result = json.loads(text)
        if "error" in result:
            print("tool error:", str(result["error"])[:200])
            return False
        payload = result.get("plain_text_response") or json.dumps(result)
        print("tool result:", payload[:220].replace("\n", " "))
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": call.get("id", "0"), "content": payload[:4000]},
        ]
        final = chat_once(base, messages, tools)
        print("final answer:", (final.get("content") or "").strip()[:300])
    return True


def mcp_selftest(base):
    print("\n=== MCP endpoint (POST /mcp)")
    status, text = post(f"{base}/mcp", {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                        "params": {"protocolVersion": "2025-06-18",
                                                   "capabilities": {},
                                                   "clientInfo": {"name": "lumina-test", "version": "1"}}})
    info = json.loads(text)["result"]["serverInfo"]
    print(f"initialize -> {status} {info['name']} {info['version']}")
    status, text = post(f"{base}/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in json.loads(text)["result"]["tools"]]
    print(f"tools/list -> {status} {len(names)} tools")
    status, text = post(f"{base}/mcp", {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                        "params": {"name": "system_info", "arguments": {}}})
    res = json.loads(text)["result"]
    print(f"tools/call system_info -> {status} isError={res['isError']}")
    status, text = post(f"{base}/mcp", {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                        "params": {"name": "shell", "arguments": {"command": "shutdown /s /t 0"}}})
    refused = json.loads(text)["result"]["isError"]
    print(f"dangerous command refused -> {refused}")
    return refused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1:8098")
    ap.add_argument("--cases", default="1")
    a = ap.parse_args()
    base = f"http://{a.host}"

    props = json.loads(get(f"{base}/props")[1])
    print("props.win_tools:", json.dumps(props.get("win_tools", {}), ensure_ascii=False)[:300])

    status, text = get(f"{base}/tools")
    catalog = json.loads(text)
    tools = [t["definition"] for t in catalog if t["tool"] in TOOL_PICK]
    print(f"GET /tools -> {status}, {len(catalog)} tools, offering {len(tools)} to the model")

    ok = mcp_selftest(base)

    def pick(names):
        return [t for t in tools if t["function"]["name"] in names]

    # question-shaped prompts: the 0.8B model answers statements with prose but
    # calls the tool for questions, so the test stays deterministic at temp 0
    ok &= run_case(base, pick({"win_list_windows"}),
                   "现在电脑上开了哪些窗口？", "list windows (zh, 1 tool)")
    ok &= run_case(base, pick({"win_read_file"}),
                   "D:/Lumina-Engine/README.md 的前 200 个字节是什么？", "read file (zh, 1 tool)")
    ok &= run_case(base, pick({"win_list_windows"}),
                   "Use the tool to list the visible windows on this computer.", "list windows (en, 1 tool)")

    print("\nRESULT:", "PASS" if ok else "PARTIAL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
