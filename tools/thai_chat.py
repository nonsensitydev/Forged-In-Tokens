"""Local Thai chat for a merged Qwen3.5 text model. Tools are proposals only."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

from fit.posttrain.qwen_tools import parse_tool_reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tools", type=Path, help="JSON list of function schemas")
    parser.add_argument("--prompt", help="One request, then exit")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    tools = json.loads(args.tools.read_text(encoding="utf8")) if args.tools else None
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = (
        Qwen3_5ForCausalLM.from_pretrained(
            args.model, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    if not args.prompt:
        print("FIT Thai 4B  |  /reset  /quit")
        if tools:
            print("Tool requests are printed only. Enter the result yourself or use /reset.")
    messages = []
    while True:
        try:
            waiting = bool(messages and messages[-1].get("tool_calls"))
            text = args.prompt or input("Tool result > " if waiting else "คุณ > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text == "/reset":
            messages.clear()
            continue
        if not text:
            continue
        if waiting:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": messages[-1]["tool_calls"][0]["id"],
                    "content": text,
                }
            )
        else:
            messages.append({"role": "user", "content": text})
        rendered = tok.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        batch = tok(rendered, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.inference_mode():
            ids = model.generate(
                **batch,
                use_cache=True,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=[
                    tok.convert_tokens_to_ids("<|im_end|>"),
                    tok.convert_tokens_to_ids("<|endoftext|>"),
                ],
                pad_token_id=tok.pad_token_id,
            )
        reply = tok.decode(ids[0, batch.input_ids.shape[1] :], skip_special_tokens=False)
        reply = reply.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
        calls = parse_tool_reply(reply, tools) if tools else []
        if calls:
            print(json.dumps(calls, ensure_ascii=False, indent=2))
            if len(calls) == 1:
                call = calls[0]
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            else:
                print("Multiple proposed calls. Starting a fresh conversation.")
                messages.clear()
        else:
            print(reply)
            messages.append({"role": "assistant", "content": reply})
        if args.prompt:
            break


if __name__ == "__main__":
    main()
