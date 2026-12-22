"""Deterministic Thai IFEval benchmark runner for Qwen3.5-compatible checkpoints."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _rel_ok(val: int, relation: str, target: int) -> bool:
    if relation == "at least":
        return val >= target
    if relation == "less than":
        return val < target
    return val == target


def verify_instruction(text: str, iid: str, kw: dict) -> bool:
    s = text.strip()
    if iid == "punctuation:no_comma":
        return "," not in s
    if iid == "detectable_format:number_highlighted_sections":
        hits = re.findall(r"\*\*[^*\n]+\*\*|\*[^*\n]+\*", s)
        return len(hits) >= int(kw.get("num_highlights", 1))
    if iid == "length_constraints:number_words":
        # Support both whitespace-delimited and Thai approximate word count (space tokens or ~5 Thai chars/word fallback)
        ws_words = len(re.findall(r"\S+", s))
        thai_est = len(re.findall(r"[ก-๙]+", s)) + len(re.findall(r"[A-Za-z0-9]+", s))
        approx = max(ws_words, thai_est, len(re.findall(r"[ก-๙]", s)) // 5)
        return _rel_ok(approx, kw.get("relation", "at least"), int(kw.get("num_words", 0)))
    if iid == "length_constraints:number_sentences":
        parts = [p for p in re.split(r"[.!?\n]+|\s{2,}", s) if p.strip()]
        return _rel_ok(len(parts), kw.get("relation", "at least"), int(kw.get("num_sentences", 0)))
    if iid == "keywords:forbidden_words":
        low = s.casefold()
        return all(str(w).casefold() not in low for w in (kw.get("forbidden_words") or []))
    if iid == "startend:quotation":
        return len(s) >= 2 and s[0] in ('"', "“") and s[-1] in ('"', "”")
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", s)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if iid == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).casefold()
        return marker in s.casefold()
    if iid == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip().strip('"“”')
        return s.rstrip('."” ').endswith(phrase.rstrip('."” '))
    if iid == "keywords:frequency":
        word = str(kw.get("keyword", "")).casefold()
        cnt = s.casefold().count(word) if word else 0
        return _rel_ok(cnt, kw.get("relation", "at least"), int(kw.get("frequency", 1)))
    if iid == "keywords:existence":
        low = s.casefold()
        return all(str(w).casefold() in low for w in (kw.get("keywords") or []))
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\*\*\*\s*\n|\n\s*\n", s) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\[\]\n]+\]", s)) >= int(kw.get("num_placeholders", 1))
    if iid == "combination:two_responses":
        parts = [p.strip() for p in s.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if iid == "language:response_language":
        lang = str(kw.get("language", "th")).lower()
        if lang == "th":
            return len(re.findall(r"[ก-๙]", s)) > max(10, len(s) * 0.3)
        if lang == "en":
            return len(re.findall(r"[A-Za-z]", s)) > max(10, len(s) * 0.4)
        return bool(s)
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", s))
    if iid == "detectable_format:json_format":
        body = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE).strip()
        try:
            json.loads(body)
            return True
        except Exception:  # noqa: BLE001
            return False
    if iid == "detectable_format:constrained_response":
        return any(
            opt in s
            for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe.", "คำตอบของฉันคือใช่", "คำตอบของฉันคือไม่", "คำตอบของฉันคืออาจจะ")
        )
    if iid == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "SECTION"))
        return len(re.findall(rf"\b{re.escape(spl)}\s*\d+", s, re.IGNORECASE)) >= int(kw.get("num_sections", 1))
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()]
        n_req = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1)) - 1
        fw = str(kw.get("first_word", "")).strip()
        return len(paras) == n_req and 0 <= nth < len(paras) and paras[nth].startswith(fw)
    return False


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, required=True, help="Path to Thai IFEval JSONL dataset.")
    p.add_argument("--limit", type=int, default=215)
    p.add_argument("--batch-size", type=int, default=6)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.data.read_text(encoding="utf8").splitlines() if l.strip()][: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    model = Qwen3_5ForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().cuda()

    prompt_ok = 0
    inst_ok = 0
    inst_total = 0
    cjk_leaks = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8") as fh:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": r["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for r in batch
            ]
            ins = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            gen = model.generate(
                **ins,
                max_new_tokens=512,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=[
                    tok.convert_tokens_to_ids("<|im_end|>"),
                    tok.convert_tokens_to_ids("<|endoftext|>"),
                ],
            )
            replies = [
                s.split("<|im_end|>")[0].strip()
                for s in tok.batch_decode(gen[:, ins.input_ids.size(-1) :], skip_special_tokens=False)
            ]
            for r, ans in zip(batch, replies, strict=True):
                checks = [
                    verify_instruction(ans, iid, kw)
                    for iid, kw in zip(r["instruction_id_list"], r["kwargs"], strict=True)
                ]
                all_ok = all(checks)
                prompt_ok += int(all_ok)
                inst_ok += sum(checks)
                inst_total += len(checks)
                has_cjk = bool(CJK_RE.search(ans))
                cjk_leaks += int(has_cjk)
                fh.write(
                    json.dumps(
                        {
                            "key": r["key"],
                            "passed": all_ok,
                            "checks": checks,
                            "cjk_leak": has_cjk,
                            "answer": ans,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            fh.flush()
            done = start + len(batch)
            if done % 30 < len(batch) or done == len(rows):
                print(
                    f"{args.model.name} {done}/{len(rows)} prompt={prompt_ok}/{done} ({100*prompt_ok/done:.1f}%) "
                    f"inst={inst_ok}/{inst_total} ({100*inst_ok/max(1,inst_total):.1f}%) cjk_leaks={cjk_leaks}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
