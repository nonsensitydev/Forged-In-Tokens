"""Discovery and aggregation of saved post-train & checkpoint benchmark results in <project>/results/."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_SUBJECT_SUFFIX_RE = re.compile(r"_(?:test|dev|val)$", re.IGNORECASE)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _extract_subject(key: str, task: str) -> str:
    raw = str(key or "").strip()
    if not raw:
        return task or "unknown"
    prefix = raw.split("-", 1)[0].strip().lower()
    cleaned = _SUBJECT_SUFFIX_RE.sub("", prefix)
    return cleaned or prefix or task or "unknown"


def _parse_test_mc_jsonl(path: Path) -> dict[str, Any]:
    """Parse Belebele Reading & ThaiExam per-subject MC evaluation JSONL."""
    rows = _read_jsonl(path)
    reading_correct = 0
    reading_total = 0
    reading_nll_sum = 0.0
    reading_nll_cnt = 0

    exam_correct = 0
    exam_total = 0
    exam_nll_sum = 0.0
    exam_nll_cnt = 0
    subjects: dict[str, dict[str, Any]] = {}

    for row in rows:
        gold = row.get("gold")
        pred = row.get("pred")
        if gold is None or pred is None:
            continue
        is_correct = int(gold == pred)
        task = str(row.get("task") or "").lower()
        key = str(row.get("key") or "")
        nll = row.get("nll")
        nll_val = float(nll) if isinstance(nll, (int, float)) else None

        if task == "reading" or key.lower().startswith("belebele"):
            reading_total += 1
            reading_correct += is_correct
            if nll_val is not None:
                reading_nll_sum += nll_val
                reading_nll_cnt += 1
        else:
            exam_total += 1
            exam_correct += is_correct
            if nll_val is not None:
                exam_nll_sum += nll_val
                exam_nll_cnt += 1
            subj = _extract_subject(key, task)
            entry = subjects.setdefault(subj, {"correct": 0, "n": 0})
            entry["n"] += 1
            entry["correct"] += is_correct

    subj_summary = {
        subj: {
            "acc": round(vals["correct"] / max(1, vals["n"]), 4),
            "correct": vals["correct"],
            "n": vals["n"],
        }
        for subj, vals in sorted(subjects.items())
    }

    reading_block = (
        {
            "acc": round(reading_correct / reading_total, 4),
            "correct": reading_correct,
            "n": reading_total,
            "avg_nll": round(reading_nll_sum / reading_nll_cnt, 4) if reading_nll_cnt else None,
        }
        if reading_total > 0
        else None
    )
    thaiexam_block = (
        {
            "acc": round(exam_correct / exam_total, 4),
            "correct": exam_correct,
            "n": exam_total,
            "avg_nll": round(exam_nll_sum / exam_nll_cnt, 4) if exam_nll_cnt else None,
            "subjects": subj_summary,
        }
        if exam_total > 0
        else None
    )
    total = reading_total + exam_total
    overall_acc = round((reading_correct + exam_correct) / total, 4) if total > 0 else None
    return {
        "reading": reading_block,
        "thaiexam": thaiexam_block,
        "overall_acc": overall_acc,
        "total": total,
    }


def _parse_ifeval_jsonl(path: Path) -> dict[str, Any] | None:
    """Parse Thai IFEval JSONL (prompt pass, instruction pass, CJK leak rate)."""
    rows = _read_jsonl(path)
    if not rows:
        return None
    prompt_passed = 0
    instr_passed = 0
    instr_total = 0
    cjk_leaks = 0
    for row in rows:
        if bool(row.get("passed")):
            prompt_passed += 1
        checks = row.get("checks")
        if isinstance(checks, list):
            instr_total += len(checks)
            instr_passed += sum(1 for c in checks if bool(c))
        if bool(row.get("cjk_leak")):
            cjk_leaks += 1
    n = len(rows)
    return {
        "prompt_acc": round(prompt_passed / n, 4),
        "prompt_passed": prompt_passed,
        "n_prompts": n,
        "instruction_acc": round(instr_passed / instr_total, 4) if instr_total > 0 else None,
        "instr_passed": instr_passed,
        "n_instructions": instr_total,
        "cjk_leak_rate": round(cjk_leaks / n, 4),
        "cjk_leak_count": cjk_leaks,
    }


def _parse_kind_pass_jsonl(path: Path) -> dict[str, Any] | None:
    """Parse kind-grouped pass/fail JSONL (tools_test or fresh math/words/tools)."""
    rows = _read_jsonl(path)
    if not rows:
        return None
    total = 0
    passed = 0
    by_kind: dict[str, dict[str, int]] = {}
    for row in rows:
        if "passed" not in row:
            continue
        ok = int(bool(row.get("passed")))
        total += 1
        passed += ok
        kind = str(row.get("kind") or "overall").strip().lower()
        bucket = by_kind.setdefault(kind, {"passed": 0, "n": 0})
        bucket["n"] += 1
        bucket["passed"] += ok
    if total == 0:
        return None
    return {
        "acc": round(passed / total, 4),
        "passed": passed,
        "n": total,
        "by_kind": {
            k: {
                "acc": round(v["passed"] / max(1, v["n"]), 4),
                "passed": v["passed"],
                "n": v["n"],
            }
            for k, v in sorted(by_kind.items())
        },
    }


def _parse_generalization_json(path: Path) -> dict[str, Any] | None:
    """Parse held-out generalization perplexity JSON (`clean` & `train` splits)."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    clean = raw.get("clean") if isinstance(raw.get("clean"), dict) else None
    train = raw.get("train") if isinstance(raw.get("train"), dict) else None
    if not clean and not train:
        return None
    clean_ppl = (
        round(float(clean["val_ppl"]), 4)
        if clean and isinstance(clean.get("val_ppl"), (int, float))
        else None
    )
    train_ppl = (
        round(float(train["val_ppl"]), 4)
        if train and isinstance(train.get("val_ppl"), (int, float))
        else None
    )
    clean_loss = (
        round(float(clean["val_loss"]), 4)
        if clean and isinstance(clean.get("val_loss"), (int, float))
        else None
    )
    train_loss = (
        round(float(train["val_loss"]), 4)
        if train and isinstance(train.get("val_loss"), (int, float))
        else None
    )
    ppl_gap = (
        round(clean_ppl - train_ppl, 4)
        if (clean_ppl is not None and train_ppl is not None)
        else None
    )
    return {
        "clean_val_loss": clean_loss,
        "clean_val_ppl": clean_ppl,
        "clean_tokens": int(clean.get("val_supervised_tokens") or 0) if clean else None,
        "train_val_loss": train_loss,
        "train_val_ppl": train_ppl,
        "train_tokens": int(train.get("val_supervised_tokens") or 0) if train else None,
        "ppl_gap": ppl_gap,
    }


def _classify_result_file(filename: str) -> tuple[str, str] | None:
    """Return ``(model_stem, suite_kind)`` for recognized benchmark result files."""
    if filename.endswith("_tools_test.jsonl"):
        return filename[: -len("_tools_test.jsonl")], "tools_test"
    if filename.endswith("_ifeval.jsonl"):
        return filename[: -len("_ifeval.jsonl")], "ifeval"
    if filename.endswith("_fresh.jsonl"):
        return filename[: -len("_fresh.jsonl")], "fresh"
    if filename.endswith("_test.jsonl"):
        return filename[: -len("_test.jsonl")], "test_mc"
    if filename.endswith("_reference.jsonl"):
        return filename[: -len("_reference.jsonl")], "reference_mc"
    if filename.endswith("_generalization.json"):
        return filename[: -len("_generalization.json")], "generalization"
    if filename.endswith(("_dev.jsonl", "_dev_rescored.jsonl")):
        return filename.rsplit(".", 1)[0], "dev"
    return None


def discover_project_benchmark_results(project_dir: Path | str) -> dict[str, Any]:
    """Scan ``<project>/results/`` and return aggregated per-model benchmark comparisons."""
    proj = Path(project_dir).resolve()
    results_dir = proj / "results"
    models_map: dict[str, dict[str, Any]] = {}
    dev_series: list[dict[str, Any]] = []
    thaiexam_subjects: set[str] = set()

    if results_dir.is_dir():
        for fp in sorted(results_dir.iterdir(), key=lambda p: p.name.lower()):
            if not fp.is_file():
                continue
            classified = _classify_result_file(fp.name)
            if classified is None:
                continue
            stem, kind = classified

            if kind == "dev":
                # Keep dev/step checkpoints separate from main test leaderboard
                sample_rows = _read_jsonl(fp)
                if not sample_rows:
                    continue
                first = sample_rows[0]
                if "gold" in first and "pred" in first:
                    parsed = _parse_test_mc_jsonl(fp)
                    dev_series.append(
                        {
                            "name": stem,
                            "file": fp.name,
                            "kind": "mc_dev",
                            "reading_acc": parsed["reading"]["acc"] if parsed["reading"] else None,
                            "thaiexam_acc": parsed["thaiexam"]["acc"] if parsed["thaiexam"] else None,
                            "overall_acc": parsed["overall_acc"],
                            "total": parsed["total"],
                        }
                    )
                elif "passed" in first:
                    parsed_k = _parse_kind_pass_jsonl(fp)
                    if parsed_k:
                        dev_series.append(
                            {
                                "name": stem,
                                "file": fp.name,
                                "kind": "tools_dev",
                                "acc": parsed_k["acc"],
                                "total": parsed_k["n"],
                                "by_kind": parsed_k["by_kind"],
                            }
                        )
                continue

            entry = models_map.setdefault(
                stem,
                {
                    "model_name": stem,
                    "files": [],
                    "reading": None,
                    "thaiexam": None,
                    "ifeval": None,
                    "tools_test": None,
                    "fresh": None,
                    "generalization": None,
                    "composite_score": None,
                    "updated_at": 0.0,
                },
            )
            entry["files"].append(fp.name)
            entry["updated_at"] = max(entry["updated_at"], float(fp.stat().st_mtime))

            if kind in ("test_mc", "reference_mc"):
                # Prefer *_test.jsonl over *_reference.jsonl if both exist for the same stem
                if kind == "reference_mc" and entry["reading"] is not None:
                    continue
                parsed = _parse_test_mc_jsonl(fp)
                entry["reading"] = parsed["reading"]
                entry["thaiexam"] = parsed["thaiexam"]
                if parsed["thaiexam"] and isinstance(parsed["thaiexam"].get("subjects"), dict):
                    thaiexam_subjects.update(parsed["thaiexam"]["subjects"].keys())
            elif kind == "ifeval":
                entry["ifeval"] = _parse_ifeval_jsonl(fp)
            elif kind == "tools_test":
                entry["tools_test"] = _parse_kind_pass_jsonl(fp)
            elif kind == "fresh":
                entry["fresh"] = _parse_kind_pass_jsonl(fp)
            elif kind == "generalization":
                entry["generalization"] = _parse_generalization_json(fp)

    models: list[dict[str, Any]] = []
    for entry in models_map.values():
        scores: list[float] = []
        if entry["reading"] and entry["reading"].get("acc") is not None:
            scores.append(float(entry["reading"]["acc"]))
        if entry["thaiexam"] and entry["thaiexam"].get("acc") is not None:
            scores.append(float(entry["thaiexam"]["acc"]))
        if entry["ifeval"] and entry["ifeval"].get("prompt_acc") is not None:
            scores.append(float(entry["ifeval"]["prompt_acc"]))
        if entry["tools_test"] and entry["tools_test"].get("acc") is not None:
            scores.append(float(entry["tools_test"]["acc"]))
        if entry["fresh"] and entry["fresh"].get("acc") is not None:
            scores.append(float(entry["fresh"]["acc"]))
        entry["suite_count"] = len(scores) + (1 if entry["generalization"] else 0)
        entry["composite_score"] = round(sum(scores) / len(scores), 4) if scores else None
        models.append(entry)

    # Sort models with more suites and higher composite score first
    models.sort(
        key=lambda m: (
            m["suite_count"],
            m["composite_score"] if m["composite_score"] is not None else -1.0,
            m["model_name"].lower(),
        ),
        reverse=True,
    )

    # Discover runnable JSONL benchmark files in project (benchmarks/ and evals/)
    runnable_files: list[dict[str, Any]] = []
    for sub in ("benchmarks", "evals"):
        sub_dir = proj / sub
        if not sub_dir.is_dir():
            continue
        for fp in sorted(sub_dir.glob("*.jsonl")):
            runnable_files.append(
                {
                    "name": fp.stem,
                    "path": str(fp),
                    "rel_path": fp.relative_to(proj).as_posix(),
                    "size_bytes": fp.stat().st_size,
                }
            )

    return {
        "project_dir": str(proj),
        "results_dir": str(results_dir),
        "has_results_dir": results_dir.is_dir(),
        "models": models,
        "thaiexam_subjects": sorted(thaiexam_subjects),
        "dev_series": dev_series,
        "runnable_files": runnable_files,
    }


__all__ = ["discover_project_benchmark_results"]
