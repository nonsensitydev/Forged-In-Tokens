"""Compile OpenAI-style transcripts into FIT's fixed-vocabulary chat turns."""

import json
import re


def encode(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")


def checked_function(function):
    name = function.get("name") if isinstance(function, dict) else None
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
        raise ValueError("Invalid tool name")
    return name


def compile_tools(messages, tools=None, *, prompt=False):
    if not isinstance(messages, list):
        return messages
    if not tools and not any(
        isinstance(m, dict) and (m.get("tool_calls") or m.get("role") == "tool") for m in messages
    ):
        return messages
    if isinstance(tools, str):
        tools = json.loads(tools)
    if tools is not None and not isinstance(tools, list):
        raise ValueError("Expected a list of tools")
    functions = {}
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("Only function tools are supported")
        fn = tool.get("function")
        name = checked_function(fn)
        if name in functions or not isinstance(fn.get("parameters", {}), dict):
            raise ValueError("Duplicate tool or invalid parameters")
        functions[name] = fn
    output = []
    pending = {}
    results = []
    for item in messages:
        if not isinstance(item, dict):
            raise ValueError("Invalid tool conversation")  # noqa: TRY004 - row validation error
        role = item.get("role")
        content = item.get("content")
        calls = item.get("tool_calls")
        if role == "tool":
            uid = item.get("tool_call_id")
            if not isinstance(uid, str) or uid not in pending or not isinstance(content, str):
                raise ValueError("Missing or unmatched tool_call_id or invalid result")
            results.append({"id": uid, "name": pending.pop(uid), "content": content})
            if not pending:
                output.append(
                    {
                        "role": "user",
                        "content": "<tool_result>" + encode(results) + "</tool_result>",
                    }
                )
                results = []
            continue
        if pending:
            raise ValueError("Missing tool result")
        if calls:
            if (
                role != "assistant"
                or not isinstance(calls, list)
                or (content is not None and not isinstance(content, str))
            ):
                raise ValueError("Expected assistant tool_calls")
            records = []
            for call in calls:
                if not isinstance(call, dict) or call.get("type", "function") != "function":
                    raise ValueError("Invalid function call")
                uid = call.get("id")
                fn = call.get("function")
                name = checked_function(fn)
                if functions and name not in functions:
                    raise ValueError("Undeclared tool")
                args = fn.get("arguments")
                if isinstance(args, str):
                    args = json.loads(args)
                if (
                    not isinstance(args, dict)
                    or not isinstance(uid, str)
                    or not uid
                    or uid in pending
                ):
                    raise ValueError("Tool calls need unique IDs and JSON object arguments")
                schema = functions.get(name, {}).get("parameters", {})
                required = schema.get("required", [])
                if not isinstance(required, list) or any(
                    not isinstance(key, str) or key not in args for key in required
                ):
                    raise ValueError("Missing required tool argument")
                pending[uid] = name
                records.append({"id": uid, "name": name, "arguments": args})
            output.append(
                {
                    "role": "assistant",
                    "content": ((content + "\n") if content else "")
                    + "<tool_call>"
                    + encode(records)
                    + "</tool_call>",
                }
            )
        else:
            output.append(dict(item))
    if pending and (results or prompt or not output or output[-1]["role"] != "assistant"):
        raise ValueError("Missing tool result")
    if functions:
        instruction = (
            "Available functions: "
            + encode(list(functions.values()))
            + '\nWhen needed, reply with <tool_call>[{"name":"...","arguments":{},"id":"..."}]</tool_call>. Use the returned <tool_result> to answer.'
        )
        if output and output[0].get("role") == "system":
            if not isinstance(output[0].get("content"), str):
                raise ValueError("Invalid system message")
            output[0]["content"] += "\n" + instruction
        else:
            output.insert(0, {"role": "system", "content": instruction})
    return output


def parse_reply(text):
    match = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if not match:
        return []
    try:
        calls = json.loads(match[1])
        if not isinstance(calls, list):
            return []
        result = []
        for call in calls:
            name = checked_function(call)
            if (
                not isinstance(call.get("id"), str)
                or not call["id"]
                or any(c["id"] == call["id"] for c in result)
                or not isinstance(call.get("arguments"), dict)
            ):
                return []
            result.append(
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": name, "arguments": encode(call["arguments"])},
                }
            )
        return result
    except (TypeError, ValueError):
        return []
