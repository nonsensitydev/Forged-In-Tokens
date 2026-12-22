"""Qwen3.5 native XML tool-calling conversation renderer and reply parser.

Renders OpenAI-style tool definitions, assistant ``tool_calls``, and ``tool`` result
messages into FIT's ``[{"role": ..., "content": ...}]`` conversation format so that
``fit.posttrain.template.render_conversation`` and ``render_prompt`` with the
``qwen35_chat`` preset match Qwen3.5's native ``apply_chat_template(enable_thinking=False)``
output byte-for-byte (excluding the trailing newline after the final ``<|im_end|>``
in ``render_conversation``).

Also provides ``parse_tool_reply`` to parse Qwen3.5 XML ``<tool_call>`` replies into
validated, schema-typed OpenAI-style tool call objects without executing any code.
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

_VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
_STOP_SUFFIXES = ("<|im_end|>", "<|endoftext|>")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")

_TOOLS_PREFIX = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
_TOOLS_SUFFIX = (
    "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block "
    "must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the "
    "function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current "
    "knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)


def _to_json(value: Any) -> str:
    """Serialize to UTF-8 JSON matching HF/Qwen3.5 Jinja ``tojson`` filter."""
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Value is not valid JSON: {exc}") from exc


def _is_valid_identifier(name: Any) -> bool:
    """Check that a tool or parameter name is a non-empty XML-safe string."""
    if not isinstance(name, str) or not name:
        return False
    if name != name.strip():
        return False
    for ch in name:
        if ch in "<>=" or ch.isspace() or ord(ch) < 32:
            return False
    return True


def _validate_tools(
    tools: Sequence[Mapping[str, Any]] | str | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Validate tool definitions and return ``(raw_tools, name -> parameters_schema)``."""
    if tools is None:
        return [], {}
    parsed_tools: Any = tools
    if isinstance(tools, str):
        try:
            parsed_tools = json.loads(tools)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON for tools: {exc}") from exc
    if isinstance(parsed_tools, (bytes, bytearray, Mapping)) or not isinstance(
        parsed_tools, Sequence
    ):
        raise ValueError("tools must be a sequence of tool definitions.")  # noqa: TRY004

    raw_tools: list[dict[str, Any]] = []
    schemas: dict[str, dict[str, Any]] = {}
    for tool in parsed_tools:
        if not isinstance(tool, Mapping):
            raise ValueError("Each tool definition must be a mapping.")  # noqa: TRY004
        tool_dict = dict(tool)
        if "type" in tool_dict and tool_dict["type"] != "function":
            raise ValueError(f"Only function tools are supported, got {tool_dict['type']!r}.")
        fn = tool_dict.get("function", tool_dict)
        if not isinstance(fn, Mapping):
            raise ValueError("Tool function definition must be a mapping.")  # noqa: TRY004
        name = fn.get("name")
        if not _is_valid_identifier(name):
            raise ValueError(f"Invalid tool function name: {name!r}.")
        assert isinstance(name, str)
        if name in schemas:
            raise ValueError(f"Duplicate tool name: {name!r}.")
        params = fn.get("parameters")
        if params is None:
            params_dict: dict[str, Any] = {}
        elif isinstance(params, Mapping):
            params_dict = dict(params)
            props = params_dict.get("properties")
            if props is not None and not isinstance(props, Mapping):
                raise ValueError(f"Tool {name!r} parameters.properties must be a mapping.")
            req = params_dict.get("required")
            if req is not None and (
                not isinstance(req, list) or any(not isinstance(k, str) for k in req)
            ):
                raise ValueError(f"Tool {name!r} parameters.required must be a list of strings.")
        else:
            raise ValueError(f"Tool {name!r} parameters must be a mapping.")

        # Ensure the tool definition is cleanly JSON-serializable (no NaN/Inf/non-JSON values).
        _to_json(tool_dict)
        raw_tools.append(tool_dict)
        schemas[name] = params_dict
    return raw_tools, schemas


def _render_content(content: Any, *, is_system_content: bool = False) -> str:
    """Mirror Qwen3.5's Jinja ``render_content`` macro."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray, Mapping)):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, Mapping):
                raise ValueError("Unexpected item type in content.")  # noqa: TRY004
            if "image" in item or "image_url" in item or item.get("type") == "image":
                if is_system_content:
                    raise ValueError("System message cannot contain images.")
                parts.append("<|vision_start|><|image_pad|><|vision_end|>")
            elif "video" in item or item.get("type") == "video":
                if is_system_content:
                    raise ValueError("System message cannot contain videos.")
                parts.append("<|vision_start|><|video_pad|><|vision_end|>")
            elif "text" in item:
                text = item["text"]
                if not isinstance(text, str):
                    raise ValueError("Content text item must be a string.")
                parts.append(text)
            else:
                raise ValueError("Unexpected item type in content.")
        return "".join(parts)
    raise ValueError("Unexpected content type.")


def _is_wrapped_tool_response(trimmed_content: str) -> bool:
    return trimmed_content.startswith("<tool_response>") and trimmed_content.endswith(
        "</tool_response>"
    )


def _format_arg_value(value: Any) -> str:
    """Format a single parameter value matching Qwen3.5's Jinja template."""
    if isinstance(value, Mapping):
        return _to_json(dict(value))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return _to_json(list(value))
    if isinstance(value, (bytes, bytearray)):
        raise ValueError("Tool argument value cannot be bytes.")  # noqa: TRY004
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Tool argument float value must be finite.")
    if value is None or isinstance(value, (str, bool, int, float)):
        return str(value)
    raise ValueError(f"Unsupported tool argument value type: {type(value).__name__}.")


def _normalize_tool_call(
    call: Any,
    declared_schemas: Mapping[str, dict[str, Any]],
) -> tuple[str | None, str, dict[str, Any]]:
    """Validate and normalize a single OpenAI or HF tool call dict."""
    if not isinstance(call, Mapping):
        raise ValueError("Each tool_call must be a mapping.")  # noqa: TRY004
    if "type" in call and call["type"] != "function":
        raise ValueError(f"Only function tool calls are supported, got {call['type']!r}.")

    call_id = call.get("id")
    if call_id is not None and (not isinstance(call_id, str) or not call_id.strip()):
        raise ValueError(f"Invalid tool_call id: {call_id!r}.")

    fn = call.get("function", call)
    if not isinstance(fn, Mapping):
        raise ValueError("tool_call.function must be a mapping.")  # noqa: TRY004

    name = fn.get("name")
    if not _is_valid_identifier(name):
        raise ValueError(f"Invalid tool_call function name: {name!r}.")
    assert isinstance(name, str)
    if declared_schemas and name not in declared_schemas:
        raise ValueError(f"Undeclared tool call: {name!r}.")

    raw_args = fn.get("arguments")
    if raw_args is None:
        args: dict[str, Any] = {}
    elif isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in tool_call arguments for {name!r}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Tool call arguments for {name!r} must be a JSON object.")
        args = parsed
    elif isinstance(raw_args, Mapping):
        args = dict(raw_args)
    else:
        raise ValueError(f"Tool call arguments for {name!r} must be a mapping or JSON string.")

    for key in args:
        if not _is_valid_identifier(key):
            raise ValueError(f"Invalid parameter name {key!r} in tool call {name!r}.")

    return call_id, name, args


def _format_tool_calls_xml(calls: Sequence[tuple[str, dict[str, Any]]], text_content: str) -> str:
    """Format one or more validated tool calls in Qwen3.5 native XML format."""
    chunks: list[str] = []
    for idx, (name, args) in enumerate(calls):
        if idx == 0:
            prefix = "\n\n<tool_call>\n" if text_content.strip() else "<tool_call>\n"
        else:
            prefix = "\n<tool_call>\n"
        lines = [f"{prefix}<function={name}>\n"]
        for arg_name, arg_value in args.items():
            lines.append(f"<parameter={arg_name}>\n{_format_arg_value(arg_value)}\n</parameter>\n")
        lines.append("</function>\n</tool_call>")
        chunks.append("".join(lines))
    return "".join(chunks)


def _build_tools_system_content(
    raw_tools: Sequence[dict[str, Any]],
    existing_system: str | None,
) -> str:
    parts = [_TOOLS_PREFIX]
    for tool in raw_tools:
        parts.append("\n" + _to_json(tool))
    parts.append(_TOOLS_SUFFIX)
    if existing_system:
        parts.append("\n\n" + existing_system)
    return "".join(parts)


def render_tool_messages(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | str | None = None,
    *,
    prompt: bool = False,
    keep_thinking: bool = False,
) -> list[dict[str, str]]:
    """Render an OpenAI-style tool conversation into FIT ``role``/``content`` messages.

    The returned list contains only ``system``, ``user``, and ``assistant`` turns with
    ``str`` content so that passing it to ``fit.posttrain.template.render_conversation``
    (``prompt=False``) or ``render_prompt`` (``prompt=True``) with the ``qwen35_chat``
    preset matches Qwen3.5's native ``apply_chat_template(enable_thinking=False)``.

    Args:
        messages: Sequence of message mappings (``system``, ``user``, ``assistant``, ``tool``).
        tools: Optional sequence of OpenAI/Qwen function tool schema mappings (or JSON string).
        prompt: When ``True``, validates that the conversation is ready for generation
            (no unresolved pending tool calls).

    Returns:
        List of ``{"role": str, "content": str}`` dicts compatible with FIT templates.

    Raises:
        ValueError: If messages, tools, tool calls, or tool results are malformed.
    """
    if (
        isinstance(messages, (str, bytes, bytearray, Mapping))
        or not isinstance(messages, Sequence)
        or len(messages) == 0
    ):
        raise ValueError("No messages provided.")

    raw_tools, declared_schemas = _validate_tools(tools)

    # First pass: validate message structure, roles, content, and find last user query.
    validated: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            raise ValueError(f"Message at index {idx} must be a mapping.")  # noqa: TRY004
        role = msg.get("role")
        if not isinstance(role, str) or role not in _VALID_ROLES:
            raise ValueError(f"Unexpected message role: {role!r}.")
        if role == "system" and idx != 0:
            raise ValueError("System message must be at the beginning.")
        if role != "assistant" and msg.get("tool_calls"):
            raise ValueError(f"Only assistant messages may contain tool_calls, got role={role!r}.")
        trimmed_content = _render_content(
            msg.get("content"), is_system_content=(role == "system")
        ).strip()
        validated.append(
            {
                "role": role,
                "content": trimmed_content,
                "raw": msg,
            }
        )

    last_query_idx: int | None = None
    for idx in range(len(validated) - 1, -1, -1):
        entry = validated[idx]
        if entry["role"] == "user" and not _is_wrapped_tool_response(entry["content"]):
            last_query_idx = idx
            break
    if last_query_idx is None:
        raise ValueError("No user query found in messages.")

    # Second pass: build FIT messages while validating tool-call / tool-result pairing.
    # Track internal metadata per emitted message to align Qwen3.5's <think> prefix
    # with FIT's qwen35_chat preset (`history = turn_idx < last_user`).
    records: list[dict[str, Any]] = []

    has_initial_system = validated[0]["role"] == "system"
    if raw_tools:
        sys_text = validated[0]["content"] if has_initial_system else None
        records.append(
            {
                "role": "system",
                "content": _build_tools_system_content(raw_tools, sys_text),
                "is_query": False,
                "after_last_query": False,
                "reasoning": "",
            }
        )
    elif has_initial_system:
        records.append(
            {
                "role": "system",
                "content": validated[0]["content"],
                "is_query": False,
                "after_last_query": False,
                "reasoning": "",
            }
        )

    pending_ids: dict[str, str] = {}
    pending_count = 0
    received_tool_results = 0
    prev_role: str | None = "system" if has_initial_system else None
    prev_assistant_had_explicit_calls = False
    prev_assistant_had_xml_call = False
    tool_buffer: list[str] = []

    def _flush_tool_buffer() -> None:
        nonlocal tool_buffer
        if tool_buffer:
            records.append(
                {
                    "role": "user",
                    "content": "\n".join(
                        f"<tool_response>\n{item}\n</tool_response>" for item in tool_buffer
                    ),
                    "is_query": False,
                    "after_last_query": False,
                    "reasoning": "",
                }
            )
            tool_buffer = []

    start_idx = 1 if has_initial_system else 0
    for idx in range(start_idx, len(validated)):
        entry = validated[idx]
        role: str = entry["role"]
        content: str = entry["content"]
        raw_msg: Mapping[str, Any] = entry["raw"]

        if role == "tool":
            if prev_role not in ("assistant", "tool"):
                raise ValueError(
                    "Tool message must follow an assistant tool call or another tool message."
                )
            tc_id = raw_msg.get("tool_call_id")
            if tc_id is not None and (not isinstance(tc_id, str) or not tc_id.strip()):
                raise ValueError(f"Invalid tool_call_id: {tc_id!r}.")

            if pending_count > 0:
                if tc_id is not None and pending_ids:
                    if tc_id not in pending_ids:
                        raise ValueError(f"Unmatched tool_call_id: {tc_id!r}.")
                    pending_ids.pop(tc_id)
                pending_count -= 1
                received_tool_results += 1
            elif prev_assistant_had_explicit_calls:
                raise ValueError("Unexpected extra tool result.")
            elif not prev_assistant_had_xml_call:
                raise ValueError("Tool message without preceding assistant tool call.")

            tool_buffer.append(content)
            prev_role = "tool"
            continue

        _flush_tool_buffer()

        if pending_count > 0:
            if role == "user" and _is_wrapped_tool_response(content):
                pending_ids.clear()
                pending_count = 0
                received_tool_results = 0
            else:
                raise ValueError("Missing tool result for pending tool call.")

        if role == "user":
            records.append(
                {
                    "role": "user",
                    "content": content,
                    "is_query": idx == last_query_idx,
                    "after_last_query": False,
                    "reasoning": "",
                }
            )
            prev_role = "user"
            prev_assistant_had_explicit_calls = False
            prev_assistant_had_xml_call = False
            continue

        # role == "assistant"
        reasoning_raw = raw_msg.get("reasoning_content")
        if isinstance(reasoning_raw, str):
            reasoning_content = reasoning_raw
        else:
            reasoning_content = ""
            if "</think>" in content:
                reasoning_content = (
                    content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                )
                content = content.split("</think>")[-1].lstrip("\n")
        reasoning_content = reasoning_content.strip()

        raw_calls = raw_msg.get("tool_calls")
        normalized_calls: list[tuple[str, dict[str, Any]]] = []
        pending_ids.clear()
        pending_count = 0
        received_tool_results = 0

        if raw_calls is not None:
            if isinstance(raw_calls, (str, bytes, bytearray, Mapping)) or not isinstance(
                raw_calls, Sequence
            ):
                raise ValueError("assistant tool_calls must be a sequence.")
            seen_ids: set[str] = set()
            for call in raw_calls:
                cid, fn_name, fn_args = _normalize_tool_call(call, declared_schemas)
                if cid is not None:
                    if cid in seen_ids:
                        raise ValueError(f"Duplicate tool_call id: {cid!r}.")
                    seen_ids.add(cid)
                    pending_ids[cid] = fn_name
                normalized_calls.append((fn_name, fn_args))
            pending_count = len(normalized_calls)

        body = content
        if normalized_calls:
            body = body + _format_tool_calls_xml(normalized_calls, content)

        records.append(
            {
                "role": "assistant",
                "content": body,
                "is_query": False,
                "after_last_query": idx > last_query_idx,
                "reasoning": reasoning_content,
            }
        )
        prev_role = "assistant"
        prev_assistant_had_explicit_calls = len(normalized_calls) > 0
        prev_assistant_had_xml_call = (not prev_assistant_had_explicit_calls) and (
            "<tool_call>" in body
        )

    _flush_tool_buffer()

    if pending_count > 0 and (prompt or received_tool_results > 0):
        raise ValueError("Missing tool result for pending tool call.")

    # Final pass: align assistant <think> blocks with FIT's qwen35_chat preset.
    # In fit.posttrain.template.render_conversation, an assistant turn at `turn_idx`
    # gets `<|im_start|>assistant\n` when `turn_idx < last_user` and
    # `<|im_start|>assistant\n<think>\n\n</think>\n\n` otherwise.
    # For assistant turns strictly after the last real user query that precede a
    # `<tool_response>` user turn (`turn_idx < last_user`), prepend the native
    # `<think>\n{reasoning}\n</think>\n\n` block so rendered output matches Qwen3.5.
    last_user_out_idx = max(
        (i for i, rec in enumerate(records) if rec["role"] == "user"), default=-1
    )
    output: list[dict[str, str]] = []
    for i, rec in enumerate(records):
        role = rec["role"]
        body = rec["content"]
        if role == "assistant" and rec["after_last_query"] and i < last_user_out_idx:
            body = f"<think>\n{rec['reasoning']}\n</think>\n\n{body}"
        elif role == "assistant" and keep_thinking and i >= last_user_out_idx:
            if rec["reasoning"]:
                body = f"<think>\n{rec['reasoning']}\n</think>\n\n{body}"
            else:
                body = f"<think>\n\n</think>\n\n{body}"
        output.append({"role": role, "content": body})
    return output


def _unwrap_param_value(raw: str) -> str:
    """Strip at most one leading and one trailing newline added by the XML template."""
    if raw.startswith("\r\n"):
        raw = raw[2:]
    elif raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\r\n"):
        raw = raw[:-2]
    elif raw.endswith("\n"):
        raw = raw[:-1]
    return raw


def _is_json_compatible(value: Any) -> bool:
    """Verify a literal-evaluated Python value is strictly JSON-safe (no sets/tuples/NaN)."""
    if value is None or isinstance(value, (bool, int, str)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_is_json_compatible(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_json_compatible(v) for k, v in value.items())
    return False


def _parse_json_or_literal(text: str) -> tuple[bool, Any]:
    """Safely parse JSON (or Python literal fallback without execution)."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return False, None
    if not _is_json_compatible(parsed):
        return False, None
    return True, parsed


def _in_enum(value: Any, enum_values: Sequence[Any]) -> bool:
    """Type-aware JSON Schema enum membership (keeps bool distinct from int)."""
    for candidate in enum_values:
        if type(value) is bool or type(candidate) is bool:
            if type(value) is type(candidate) and value == candidate:
                return True
        elif value == candidate:
            return True
    return False


def _validate_parsed_value(value: Any, schema: Mapping[str, Any] | None) -> tuple[bool, Any]:
    """Validate an already-parsed JSON value (nested array item or object field) against schema."""
    if not schema or not isinstance(schema, Mapping):
        return _is_json_compatible(value), value

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        for sub in schema["anyOf"]:
            ok, coerced = _validate_parsed_value(value, sub)
            if ok:
                return True, coerced
        return False, None
    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        for sub in schema["oneOf"]:
            ok, coerced = _validate_parsed_value(value, sub)
            if ok:
                return True, coerced
        return False, None

    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        for t in schema_type:
            sub_schema = dict(schema)
            sub_schema["type"] = t
            ok, coerced = _validate_parsed_value(value, sub_schema)
            if ok:
                return True, coerced
        return False, None

    if schema_type == "string":
        if not isinstance(value, str):
            return False, None
    elif schema_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return False, None
    elif schema_type == "number":
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            return False, None
    elif schema_type == "boolean":
        if not isinstance(value, bool):
            return False, None
    elif schema_type == "null":
        if value is not None:
            return False, None
    elif schema_type == "array":
        if not isinstance(value, list):
            return False, None
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            validated_items: list[Any] = []
            for item in value:
                ok, coerced_item = _validate_parsed_value(item, item_schema)
                if not ok:
                    return False, None
                validated_items.append(coerced_item)
            value = validated_items
    elif schema_type == "object":
        if not isinstance(value, dict):
            return False, None
        ok, validated_obj = _validate_object_mapping(value, schema)
        if not ok:
            return False, None
        value = validated_obj

    enum_values = schema.get("enum")
    if isinstance(enum_values, list) and not _in_enum(value, enum_values):
        return False, None

    return True, value


def _validate_object_mapping(
    obj: dict[str, Any], schema: Mapping[str, Any]
) -> tuple[bool, dict[str, Any]]:
    """Validate a parsed dict against a JSON Schema object definition."""
    if not all(isinstance(k, str) for k in obj):
        return False, {}
    props = schema.get("properties")
    props_map = props if isinstance(props, Mapping) else {}
    required = schema.get("required")
    if isinstance(required, list):
        for req_key in required:
            if not isinstance(req_key, str) or req_key not in obj:
                return False, {}

    additional = schema.get("additionalProperties", True)
    result: dict[str, Any] = {}
    for key, val in obj.items():
        if key in props_map and isinstance(props_map[key], Mapping):
            ok, coerced = _validate_parsed_value(val, props_map[key])
            if not ok:
                return False, {}
            result[key] = coerced
        elif additional is False:
            return False, {}
        elif isinstance(additional, Mapping):
            ok, coerced = _validate_parsed_value(val, additional)
            if not ok:
                return False, {}
            result[key] = coerced
        else:
            if not _is_json_compatible(val):
                return False, {}
            result[key] = val
    return True, result


def _coerce_param_value(raw_value: str, schema: Mapping[str, Any] | None) -> tuple[bool, Any]:
    """Coerce a raw XML parameter string into the Python type specified by ``schema``."""
    if not schema or not isinstance(schema, Mapping):
        # Untyped fallback: parse valid JSON literals/containers, otherwise keep string.
        stripped = raw_value.strip()
        if stripped in ("true", "True"):
            return True, True
        if stripped in ("false", "False"):
            return True, False
        if stripped in ("null", "None"):
            return True, None
        if stripped and stripped[0] in "[{":
            ok, parsed = _parse_json_or_literal(stripped)
            if ok and isinstance(parsed, (list, dict)):
                return True, parsed
        return True, raw_value

    for union_key in ("anyOf", "oneOf"):
        variants = schema.get(union_key)
        if isinstance(variants, list):
            # Try non-string schemas before string so `"null"` / `"42"` coerce cleanly.
            ordered = [
                s for s in variants if not (isinstance(s, Mapping) and s.get("type") == "string")
            ]
            ordered += [s for s in variants if isinstance(s, Mapping) and s.get("type") == "string"]
            for sub in ordered:
                ok, coerced = _coerce_param_value(
                    raw_value, sub if isinstance(sub, Mapping) else None
                )
                if ok:
                    enum_values = schema.get("enum")
                    if isinstance(enum_values, list) and not _in_enum(coerced, enum_values):
                        continue
                    return True, coerced
            return False, None

    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        ordered_types = [t for t in schema_type if t != "string"]
        if "string" in schema_type:
            ordered_types.append("string")
        for t in ordered_types:
            sub_schema = dict(schema)
            sub_schema["type"] = t
            ok, coerced = _coerce_param_value(raw_value, sub_schema)
            if ok:
                return True, coerced
        return False, None

    val: Any
    if schema_type == "string":
        val = raw_value
    elif schema_type == "integer":
        stripped = raw_value.strip()
        if not _INT_RE.match(stripped):
            return False, None
        try:
            val = int(stripped)
        except ValueError:
            return False, None
    elif schema_type == "number":
        stripped = raw_value.strip()
        if not stripped or not _FLOAT_RE.match(stripped):
            return False, None
        if _INT_RE.match(stripped):
            try:
                val = int(stripped)
            except ValueError:
                return False, None
        else:
            try:
                val = float(stripped)
            except ValueError:
                return False, None
            if not math.isfinite(val):
                return False, None
    elif schema_type == "boolean":
        stripped = raw_value.strip().lower()
        if stripped == "true":
            val = True
        elif stripped == "false":
            val = False
        else:
            return False, None
    elif schema_type == "null":
        stripped = raw_value.strip().lower()
        if stripped in ("null", "none"):
            val = None
        else:
            return False, None
    elif schema_type == "array":
        stripped = raw_value.strip()
        ok, parsed = _parse_json_or_literal(stripped)
        if not ok or not isinstance(parsed, list):
            return False, None
        ok, val = _validate_parsed_value(parsed, schema)
        if not ok:
            return False, None
    elif schema_type == "object":
        stripped = raw_value.strip()
        ok, parsed = _parse_json_or_literal(stripped)
        if not ok or not isinstance(parsed, dict):
            return False, None
        ok, val = _validate_object_mapping(parsed, schema)
        if not ok:
            return False, None
    else:
        # Schema exists (e.g. only `enum`) without an explicit `type`.
        enum_values = schema.get("enum")
        if isinstance(enum_values, list):
            if _in_enum(raw_value, enum_values):
                return True, raw_value
            ok, parsed = _parse_json_or_literal(raw_value.strip())
            if ok and _in_enum(parsed, enum_values):
                return True, parsed
            return False, None
        return _coerce_param_value(raw_value, None)

    enum_values = schema.get("enum")
    if isinstance(enum_values, list) and not _in_enum(val, enum_values):
        return False, None

    return True, val


def _parse_parameters_xml(fn_body: str) -> dict[str, str] | None:
    """Parse ``<parameter=name>value</parameter>`` blocks inside ``<function=...>``."""
    params: dict[str, str] = {}
    pos = 0
    n = len(fn_body)
    open_prefix = "<parameter="
    close_tag = "</parameter>"

    while pos < n:
        while pos < n and fn_body[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if not fn_body.startswith(open_prefix, pos):
            return None
        gt = fn_body.find(">", pos + len(open_prefix))
        if gt == -1:
            return None
        param_name = fn_body[pos + len(open_prefix) : gt]
        if not _is_valid_identifier(param_name) or param_name in params:
            return None
        val_start = gt + 1
        close_idx = fn_body.find(close_tag, val_start)
        if close_idx == -1:
            return None
        raw_val = fn_body[val_start:close_idx]
        if open_prefix in raw_val:
            return None
        params[param_name] = _unwrap_param_value(raw_val)
        pos = close_idx + len(close_tag)

    return params


def _extract_xml_tool_calls(text: str) -> list[tuple[str, dict[str, str]]] | None:
    """Extract raw ``(function_name, {param: raw_str})`` tuples from a Qwen3.5 reply.

    Returns ``[]`` if the reply contains no ``<tool_call>`` block, or ``None`` if any
    tool-call markup is malformed.
    """
    body = text
    # Ignore any thinking section before tool calls, and reject unclosed `<think>`,
    # while leaving literal `</think>` text inside a `<parameter>` value untouched.
    stripped_start = body.lstrip()
    if stripped_start.startswith("<think>"):
        end_think = stripped_start.find("</think>")
        if end_think == -1:
            return None
        body = stripped_start[end_think + len("</think>") :]
        if "<think>" in body.split("<tool_call>", 1)[0]:
            return None
    else:
        first_tc = body.find("<tool_call>")
        prefix = body if first_tc == -1 else body[:first_tc]
        if "</think>" in prefix:
            body = body[prefix.rfind("</think>") + len("</think>") :]
        elif "<think>" in prefix:
            return None

    # Strip trailing stop tokens if decoded with special tokens intact.
    body = body.rstrip()
    changed = True
    while changed:
        changed = False
        for stop in _STOP_SUFFIXES:
            if body.endswith(stop):
                body = body[: -len(stop)].rstrip()
                changed = True

    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    first_open = body.find(open_tag)
    if first_open == -1:
        if close_tag in body:
            return None
        return []
    if close_tag in body[:first_open]:
        return None

    calls: list[tuple[str, dict[str, str]]] = []
    pos = first_open
    n = len(body)
    while pos < n:
        while pos < n and body[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if not body.startswith(open_tag, pos):
            return None
        close_idx = body.find(close_tag, pos + len(open_tag))
        if close_idx == -1:
            return None
        inner = body[pos + len(open_tag) : close_idx]
        if open_tag in inner:
            return None

        inner_stripped = inner.strip()
        if not inner_stripped.startswith("<function=") or not inner_stripped.endswith(
            "</function>"
        ):
            return None
        gt = inner_stripped.find(">", len("<function="))
        fn_end = len(inner_stripped) - len("</function>")
        if gt == -1 or gt >= fn_end:
            return None
        fn_name = inner_stripped[len("<function=") : gt]
        if not _is_valid_identifier(fn_name):
            return None
        fn_body = inner_stripped[gt + 1 : fn_end]
        if "</function>" in fn_body or "<function=" in fn_body:
            return None

        raw_params = _parse_parameters_xml(fn_body)
        if raw_params is None:
            return None
        calls.append((fn_name, raw_params))
        pos = close_idx + len(close_tag)

    return calls


def parse_tool_reply(
    text: str,
    tools: Sequence[Mapping[str, Any]] | str | None = None,
) -> list[dict[str, Any]]:
    """Parse a Qwen3.5 XML reply into OpenAI-style tool call dicts without execution.

    Validates XML structure, declared tool names, required parameters, and JSON Schema
    types. Any malformed or schema-violating reply returns ``[]``.

    Args:
        text: Raw assistant reply text (may include optional ``<think>...</think>``
            and/or natural-language preamble before the first ``<tool_call>``).
        tools: Declared tool schemas (OpenAI or bare function definitions, or JSON string).
            When provided (even as ``[]``), only declared tools are accepted and parameter
            values are coerced/validated according to each tool's schema.

    Returns:
        List of ``{"id": str, "type": "function", "function": {"name": str, "arguments": str}}``
        dicts, where ``function.arguments`` is a UTF-8 JSON object string, or ``[]`` if no
        valid tool call is present.
    """
    if not isinstance(text, str) or not text:
        return []

    has_tool_registry = tools is not None
    if has_tool_registry:
        try:
            _, declared_schemas = _validate_tools(tools)
        except ValueError:
            return []
    else:
        declared_schemas = {}

    raw_calls = _extract_xml_tool_calls(text)
    if not raw_calls:
        return []

    parsed_calls: list[dict[str, Any]] = []
    for idx, (fn_name, raw_params) in enumerate(raw_calls, start=1):
        if has_tool_registry:
            if fn_name not in declared_schemas:
                return []
            param_schema = declared_schemas[fn_name]
        else:
            param_schema = {}

        props = param_schema.get("properties")
        props_map = props if isinstance(props, Mapping) else {}
        required = param_schema.get("required")
        if isinstance(required, list):
            for req_key in required:
                if not isinstance(req_key, str) or req_key not in raw_params:
                    return []

        additional = param_schema.get("additionalProperties", True)
        typed_args: dict[str, Any] = {}
        for param_name, raw_val in raw_params.items():
            if param_name in props_map and isinstance(props_map[param_name], Mapping):
                ok, coerced = _coerce_param_value(raw_val, props_map[param_name])
                if not ok:
                    return []
                typed_args[param_name] = coerced
            elif additional is False:
                return []
            elif isinstance(additional, Mapping):
                ok, coerced = _coerce_param_value(raw_val, additional)
                if not ok:
                    return []
                typed_args[param_name] = coerced
            else:
                ok, coerced = _coerce_param_value(raw_val, None)
                if not ok:
                    return []
                typed_args[param_name] = coerced

        try:
            args_json = _to_json(typed_args)
        except ValueError:
            return []

        parsed_calls.append(
            {
                "id": f"call_{idx}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": args_json,
                },
            }
        )

    return parsed_calls


__all__ = [
    "parse_tool_reply",
    "render_tool_messages",
]
