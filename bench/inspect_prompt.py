#!/usr/bin/env python
"""Reconstruct exactly what the WebUI sends to the model and how it is rendered.

- reads a conversation export (JSONL) from the WebUI
- fetches /props (chat template) and /tools (tool catalog) from a running server
- renders the Qwen jinja chat template the same way llama-server does
- tokenizes the result through POST /tokenize so the numbers match prompt_n

usage: python bench/inspect_prompt.py <conv.jsonl> [--host 127.0.0.1:8080]
                                          [--browser-tools] [--turn N]
"""
import argparse
import json
import sys
import urllib.request

from jinja2 import Environment, StrictUndefined

GET_DATETIME = {
    "type": "function",
    "function": {
        "name": "get_datetime",
        "description": "Returns the current local date and time in ISO 8601 format, with the IANA time zone name",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}
BROWSER_GET_INFO = {
    "type": "function",
    "function": {
        "name": "get_info",
        "description": "Get runtime info (OS name), may call when user asks about local files or shell commands",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def get_json(url, data=None):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def load_conv(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    messages = []
    for r in rows:
        if r.get("type") != "message":
            continue
        m = r["message"]
        if m.get("type") in ("root", None) and m.get("role") == "system" and not (m.get("content") or "").strip():
            continue  # the WebUI's empty root node is not sent
        messages.append({"role": m["role"], "content": m.get("content") or ""})
    return messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conv")
    ap.add_argument("--host", default="127.0.0.1:8080")
    ap.add_argument("--browser-tools", action="store_true", help="also send get_datetime + get_info (WebUI default)")
    ap.add_argument("--turn", type=int, default=1, help="render up to N user turns (default 1)")
    ap.add_argument("--show", type=int, default=0, help="print the first N characters of the rendered prompt")
    a = ap.parse_args()
    base = f"http://{a.host}"

    props = get_json(f"{base}/props")
    template = props["chat_template"]
    catalog = get_json(f"{base}/tools")
    tools = [t["definition"] for t in catalog]
    if a.browser_tools:
        tools += [GET_DATETIME, BROWSER_GET_INFO]

    messages = load_conv(a.conv)
    # keep the first N user turns (plus the assistant replies before them)
    cut = len(messages)
    seen = 0
    for i, m in enumerate(messages):
        if m["role"] == "user":
            seen += 1
            if seen == a.turn:
                cut = i + 1
                break
    messages = messages[:cut]

    env = Environment(undefined=StrictUndefined, trim_blocks=False, lstrip_blocks=False)
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
    tpl = env.from_string(template)
    prompt = tpl.render(
        messages=messages,
        tools=tools,
        add_generation_prompt=True,
        bos_token="",
        eos_token="<|im_end|>",
    )

    n = get_json(f"{base}/tokenize", json.dumps({"content": prompt}).encode())["tokens"]
    tool_bytes = len(json.dumps(tools, ensure_ascii=False).encode())

    print(f"messages sent: {len(messages)} -> {[m['role'] for m in messages]}")
    print(f"tools sent   : {len(tools)} ({[t['function']['name'] for t in tools][:6]}...)")
    print(f"tool JSON    : {tool_bytes} bytes")
    print(f"prompt       : {len(prompt)} chars, {len(n)} tokens")
    if a.show:
        print("---- rendered prompt (head) ----")
        print(prompt[: a.show])
    return 0


if __name__ == "__main__":
    sys.exit(main())
