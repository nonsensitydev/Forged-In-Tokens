"""Greedy Thai native tool evaluation. This never invokes a function."""

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

from fit.posttrain.qwen_tools import parse_tool_reply


def fn(name, description, fields):
    props = {p.split(":")[0]: {"type": p.split(":")[1]} for p in fields.split()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": list(props),
                "additionalProperties": False,
            },
        },
    }


def fixtures(test=False):
    names = [
        "lookup_sky",
        "convert_cash",
        "look_up_ticket",
        "find_titles",
        "get_air",
        "next_departure",
        "cafe_locator",
        "add_minutes",
        "calc_product",
        "check_seats",
        "postal_code",
        "museum_hours",
    ]
    rules = [
        ("สภาพอากาศของเมืองที่ระบุ", "location:string", "ตรวจสภาพอากาศตอนนี้ของ{location}ให้หน่อย"),
        (
            "แปลงเงินตามอัตราแลกเปลี่ยน",
            "value:number from_code:string to_code:string",
            "ถ้าแลก {value} {from_code} จะได้ {to_code} เท่าไหร่ตามเรตตอนนี้",
        ),
        (
            "ตรวจความคืบหน้าของคำร้อง",
            "request_id:string",
            "เรื่องร้องเรียนที่แจ้งไว้เลขที่ {request_id} ดำเนินการถึงขั้นไหนแล้ว",
        ),
        ("ค้นชื่อหนังสือตามหัวข้อ", "topic:string count:integer", "ค้นหนังสือหัวข้อ{topic}มาให้ดู {count} เล่ม"),
        ("ค่าฝุ่นและคุณภาพอากาศ", "area:string", "ขอค่า PM2.5 แถว{area}ตอนนี้ที"),
        ("เช็กเที่ยวรถบัสรอบถัดไป", "start:string end:string", "รถทัวร์ออกจาก{start}ไป{end}รอบต่อไปกี่โมง"),
        (
            "ค้นหาร้านกาแฟในย่านที่ระบุ",
            "neighborhood:string radius_km:number",
            "ช่วยหาร้านกาแฟรอบ{neighborhood}ในระยะ {radius_km} กิโลเมตร",
        ),
        (
            "บวกนาทีเข้ากับเวลา 24 ชั่วโมง",
            "clock:string minutes:integer",
            "ใช้เครื่องมือบวกเวลา {clock} ไปอีก {minutes} นาที",
        ),
        ("คูณจำนวนเต็มสองจำนวน", "x:integer y:integer", "เรียกเครื่องมือคูณ {x} กับ {y} ให้หน่อย"),
        (
            "ตรวจที่นั่งว่างของเที่ยวบิน",
            "flight_no:string people:integer",
            "ไฟลต์ {flight_no} ยังมีที่ว่างสำหรับ {people} ท่านไหม",
        ),
        (
            "ค้นหารหัสไปรษณีย์รายตำบล",
            "subdistrict:string province:string",
            "ขอรหัสไปรษณีย์ของตำบล{subdistrict} จังหวัด{province}",
        ),
        ("ตรวจเวลาเปิดปิดของพิพิธภัณฑ์", "museum:string", "วันนี้{museum}เปิดกี่โมง ช่วยตรวจให้ที"),
    ]
    cities = ["สุรินทร์", "สตูล", "ยโสธร", "อำนาจเจริญ", "พิจิตร", "บึงกาฬ", "เพชรบุรี", "มุกดาหาร"]
    rng = random.Random(2 + test)
    funcs = [fn(n, d, f) for n, (d, f, _) in zip(names, rules)]
    for i in range(6 if test else 0, 12 if test else 6):
        for j in range(6):
            n = names[i]
            fields = funcs[i]["function"]["parameters"]["required"]
            a, b = rng.sample(cities, 2)
            vals = {
                "location": a,
                "value": 125 + 145 * j,
                "from_code": "GBP",
                "to_code": "THB",
                "request_id": f"MR-{4501 + j}",
                "topic": ["ดนตรีแจ๊ส", "อักษรไทย", "เห็ดป่า", "ปะการัง", "ไวยากรณ์", "ขนมไทย"][j],
                "count": j + 2,
                "area": a,
                "start": a,
                "end": b,
                "neighborhood": ["สะพานควาย", "สนามเป้า", "สามย่าน", "ตลาดน้อย", "อารีย์", "ทองหล่อ"][j],
                "radius_km": j + 1,
                "clock": f"1{j}:45",
                "minutes": 10 + j,
                "x": 411 + j,
                "y": 28 + j,
                "flight_no": f"TG2{j}1",
                "people": 2 + j,
                "subdistrict": "ในเมือง",
                "province": a,
                "museum": [
                    "พิพิธภัณฑ์ผ้า",
                    "มิวเซียมสยาม",
                    "พิพิธภัณฑ์สัตว์น้ำ",
                    "พิพิธภัณฑ์ช้าง",
                    "พิพิธภัณฑ์ดิน",
                    "พิพิธภัณฑ์ภาพยนตร์",
                ][j],
            }
            args = {k: vals[k] for k in fields}
            tools = [funcs[i]] + rng.sample([u for u in funcs if u != funcs[i]], 3)
            rng.shuffle(tools)
            q = rules[i][2].format(**args)
            yield "call", tools, [{"role": "user", "content": q}], (n, args)
            if j < 2:
                missing = fields[-1]
                q = (
                    "ต้องการ" + rules[i][0] + " แต่ยังไม่ได้ระบุ" + missing + " ถามฉันเพิ่มเติมก่อน อย่าเดาข้อมูล"
                    if not test or j == 0
                    else "ช่วย" + rules[i][0] + "ให้ที ยังขาดข้อมูลอะไรบ้าง"
                )
                yield "clarify", tools, [{"role": "user", "content": q}], None
            if j in (2, 3):
                q = [
                    "ช่วยบอกคำตรงข้ามของคำว่าเย็น",
                    "แต่งประโยคสั้น ๆ ที่มีคำว่าภูเขา",
                    "บอกชื่อผลไม้สีเหลืองหนึ่งชนิด",
                    "เขียนคำขอบคุณสั้น ๆ ให้เพื่อน",
                    "คำว่าห้องสมุดภาษาอังกฤษคืออะไร",
                    "ช่วยยกตัวอย่างคำควบกล้ำภาษาไทย",
                ][i % 6]
                yield "direct", tools, [{"role": "user", "content": q}], None
            if j >= 4:
                tools = [fn("shipment_status", "ค้นข้อมูลการจัดส่งสินค้า", "code:string")]
                code = f"SX{int(test) * 500 + 100 + i * 10 + j}"
                ref = f"BOX-{rng.randint(12000, 99000)}"
                msgs = [
                    {"role": "user", "content": f"ช่วยตรวจเลขตู้รับพัสดุของ {code} ให้ที"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "id": "a",
                                "function": {
                                    "name": "shipment_status",
                                    "arguments": {"code": code},
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "a", "content": json.dumps({"locker": ref})},
                ]
                yield "result", tools, msgs, ref


def load(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if info["missing_keys"]:
        raise RuntimeError(str(info["missing_keys"])[:300])
    return tokenizer, model.eval().cuda()


@torch.inference_mode()
def generate(tok, model, items, n):
    strings = [
        tok.apply_chat_template(
            messages,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for _, tools, messages, _ in items
    ]
    ins = tok(strings, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    y = model.generate(
        **ins,
        max_new_tokens=n,
        do_sample=False,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=[
            tok.convert_tokens_to_ids("<|im_end|>"),
            tok.convert_tokens_to_ids("<|endoftext|>"),
        ],
    )
    return [
        s.split("<|im_end|>")[0].strip()
        for s in tok.batch_decode(y[:, ins.input_ids.size(-1) :], skip_special_tokens=False)
    ]


def evaluate(tok, model, path, test=False):
    rows = list(fixtures(test))
    counts = {}
    with path.open("w", encoding="utf8") as f:
        for i in range(0, len(rows), 6):
            batch = rows[i : i + 6]
            for (kind, tools, ms, expected), out in zip(
                batch, generate(tok, model, batch, 104), strict=True
            ):
                calls = parse_tool_reply(out, tools)
                correct = bool(out) and "<tool_call>" not in out and not calls
                if kind == "call":
                    correct = (
                        len(calls) == 1
                        and calls[0]["function"]["name"] == expected[0]
                        and json.loads(calls[0]["function"]["arguments"]) == expected[1]
                    )
                elif kind == "result":
                    correct = correct and expected in out
                elif kind == "clarify":
                    correct = correct and any(
                        x in out
                        for x in [
                            "ใด",
                            "กี่",
                            "ระบุ",
                            "แจ้ง",
                            "ไหน",
                            "อะไร",
                            "เท่าไหร่",
                            "ขอ",
                            "บอก",
                            "กรุณา",
                            "?",
                        ]
                    )
                c = counts.setdefault(kind, [0, 0])
                c[0] += int(correct)
                c[1] += 1
                f.write(
                    json.dumps(
                        {
                            "kind": kind,
                            "prompt": ms[0]["content"],
                            "expected": expected,
                            "answer": out,
                            "passed": correct,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            print(counts, flush=True)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    evaluate(*load(args.model), args.output, args.test)
