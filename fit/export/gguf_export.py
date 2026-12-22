"""Automated llama.cpp GGUF converter and quantization runner (with explicit detection)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fit.core import lineage
from fit.core.progress import ProgressCallback, ProgressTracker
from fit.export.hf_export import export_hf


def _has_vision_encoder(hf_dir: Path) -> bool:
    """Return True if the HF config declares a vision encoder (e.g., Qwen3.5 VL)."""
    cfg_path = hf_dir / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if isinstance(cfg.get("vision_config"), dict):
        return True
    thinker = cfg.get("thinker_config")
    return isinstance(thinker, dict) and isinstance(thinker.get("vision_config"), dict)


def _is_qwen35_arch(hf_dir: Path) -> bool:
    """Return True if the HF config represents a Qwen3.5 architecture."""
    cfg_path = hf_dir / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if str(cfg.get("model_type") or "").lower() in {"qwen3_5", "qwen3_5_text"}:
        return True
    archs = cfg.get("architectures") or []
    return any("Qwen3_5" in str(a) for a in archs)


def _build_modelfile_text(
    gguf_name: str,
    *,
    is_qwen35: bool,
    mmproj_name: str | None = None,
) -> str:
    if is_qwen35:
        lines = [f"FROM ./{gguf_name}"]
        if mmproj_name:
            lines.append(f"FROM ./{mmproj_name}")
        lines.extend(
            [
                "TEMPLATE {{ .Prompt }}",
                "RENDERER qwen3.5",
                "PARSER qwen3.5",
                "PARAMETER presence_penalty 1.5",
                "PARAMETER temperature 1",
                "PARAMETER top_k 20",
                "PARAMETER top_p 0.95",
            ]
        )
        return "\n".join(lines) + "\n"
    lines = [f"FROM ./{gguf_name}"]
    if mmproj_name:
        lines.append(f"FROM ./{mmproj_name}")
    lines.extend(
        [
            "PARAMETER temperature 0.6",
            "PARAMETER top_p 0.95",
            "PARAMETER top_k 20",
            "PARAMETER num_ctx 8192",
        ]
    )
    return "\n".join(lines) + "\n"


def _resolve_pretrained_hf_dir(checkpoint_dir: Path) -> Path | None:
    """Return a ready-to-convert Hugging Face safetensors dir if this checkpoint wraps one."""
    ckpt = Path(checkpoint_dir).resolve()
    if (ckpt / "config.json").is_file() and any(ckpt.glob("*.safetensors")):
        return ckpt
    for meta_name in ("pretrained_manifest.json", "posttrain_meta.json"):
        meta_file = ckpt / meta_name
        if not meta_file.is_file():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        hf_dir_raw = meta.get("hf_dir")
        if hf_dir_raw:
            cand = Path(str(hf_dir_raw)).expanduser().resolve()
            if (cand / "config.json").is_file() and any(cand.glob("*.safetensors")):
                return cand
    return None


def detect_llama_cpp(llama_cpp_dir: Path | None = None) -> dict[str, Any]:
    """Locate `convert_hf_to_gguf.py` and `llama-quantize` without inventing fake binaries."""
    search_dirs: list[Path] = []
    if llama_cpp_dir is not None:
        search_dirs.append(Path(llama_cpp_dir))
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))
    repo_tools = Path(__file__).resolve().parents[2] / "tools" / "llama_cpp"
    if repo_tools.is_dir():
        search_dirs.append(repo_tools)

    converter: Path | None = None
    quantize_bin: Path | None = None

    for base in search_dirs:
        if not base.exists():
            continue
        for cand in (base / "convert_hf_to_gguf.py", base / "convert-hf-to-gguf.py"):
            if cand.is_file():
                converter = cand
                break
        for q_name in (
            "llama-quantize",
            "llama-quantize.exe",
            "build/bin/llama-quantize",
            "build/bin/Release/llama-quantize.exe",
        ):
            qcand = base / q_name
            if qcand.is_file():
                quantize_bin = qcand
                break

    if converter is None:
        found = shutil.which("convert_hf_to_gguf.py")
        if found:
            converter = Path(found)
    if quantize_bin is None:
        found_q = shutil.which("llama-quantize")
        if found_q:
            quantize_bin = Path(found_q)

    return {
        "available": converter is not None,
        "converter_script": str(converter) if converter else None,
        "quantize_binary": str(quantize_bin) if quantize_bin else None,
        "missing": [
            name
            for name, val in (
                ("convert_hf_to_gguf.py", converter),
                ("llama-quantize", quantize_bin),
            )
            if val is None
        ],
    }


def export_gguf(
    checkpoint_dir: Path,
    tokenizer_path: Path | None,
    output_dir: Path,
    *,
    quantizations: Sequence[str] = ("F16", "Q8_0", "Q4_K_M"),
    llama_cpp_dir: Path | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Export HF safetensors and convert/quantize to GGUF via llama.cpp if installed."""
    tracker = ProgressTracker(
        step_total=2,
        stage_weights={"export_hf": (0.0, 40.0), "gguf": (40.0, 100.0)},
        eta_scope="job",
    )

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    def _on_hf(ev: dict[str, Any]) -> None:
        if ev.get("phase") == "completed":
            return
        if tracker.phase != "export_hf":
            _emit(
                tracker.start_phase(
                    "export_hf",
                    "Stage 1: Exporting HF Source",
                    step_index=1,
                    total=ev.get("total"),
                    unit=str(ev.get("unit") or "steps"),
                    message=str(ev.get("message") or ""),
                )
            )
        elif ev.get("current") is not None:
            _emit(
                tracker.update(
                    float(ev["current"]),
                    total=ev.get("total"),
                    unit=str(ev.get("unit") or "steps"),
                    message=str(ev.get("message") or ""),
                    force=bool(ev.get("_force")),
                )
            )

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pretrained_hf = _resolve_pretrained_hf_dir(checkpoint_dir)
    if pretrained_hf is not None:
        hf_dir = pretrained_hf
        hf_manifest: dict[str, Any] = {
            "source_mode": "pretrained_hf_direct",
            "hf_dir": str(hf_dir),
            "checkpoint_dir": str(Path(checkpoint_dir).resolve()),
        }
        _emit(
            tracker.start_phase(
                "export_hf",
                "Stage 1: Using Pretrained HF Source",
                step_index=1,
                total=1,
                unit="steps",
                message=f"Direct HF source: {hf_dir.name}",
            )
        )
        _emit(tracker.update(1, 1, unit="steps", message=f"Verified HF weights in {hf_dir}", force=True))
    else:
        if tokenizer_path is None:
            raise FileNotFoundError(
                "No scratch tokenizer found for FIT checkpoint export. Train a tokenizer or select a pretrained HF checkpoint."
            )
        hf_dir = out_dir / "hf_source"
        hf_manifest = export_hf(
            checkpoint_dir,
            tokenizer_path,
            hf_dir,
            architecture="llama",
            progress_cb=_on_hf if progress_cb is not None else None,
        )

    tools = detect_llama_cpp(llama_cpp_dir)
    if not tools["available"]:
        _emit(tracker.complete("HF source exported; llama.cpp unavailable for GGUF quantization"))
        return {
            "available": False,
            "hf_dir": str(hf_dir),
            "hf_manifest": hf_manifest,
            "missing": tools["missing"],
            "outputs": {},
            "instructions": (
                "Install llama.cpp and set LLAMA_CPP_DIR (or pass llama_cpp_dir) containing "
                "convert_hf_to_gguf.py and llama-quantize to build F16/Q8_0/Q4_K_M GGUF files."
            ),
            "suggested_commands": [
                f"python convert_hf_to_gguf.py {hf_dir} --outfile {out_dir / 'model-f16.gguf'} --outtype f16",
                f"llama-quantize {out_dir / 'model-f16.gguf'} {out_dir / 'model-Q8_0.gguf'} Q8_0",
                f"llama-quantize {out_dir / 'model-f16.gguf'} {out_dir / 'model-Q4_K_M.gguf'} Q4_K_M",
            ],
        }

    converter = Path(tools["converter_script"])
    quantizer = Path(tools["quantize_binary"]) if tools["quantize_binary"] else None
    outputs: dict[str, dict[str, Any]] = {}

    extra_quants = [q for q in quantizations if q != "F16"]
    total_gguf_steps = 1 + (len(extra_quants) if quantizer is not None else 0)
    _emit(
        tracker.start_phase(
            "gguf",
            "Stage 2: GGUF Conversion & Quantization",
            step_index=2,
            total=total_gguf_steps,
            unit="steps",
            message="Converting HF safetensors to F16 GGUF…",
        )
    )

    base_outtype = "bf16" if "BF16" in [q.upper() for q in quantizations] else "f16"
    base_label = base_outtype.upper()
    f16_path = out_dir / f"model-{base_label}.gguf"
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(converter.parent) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(converter),
            str(hf_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            base_outtype,
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-1200:]
        raise RuntimeError(f"convert_hf_to_gguf.py failed (exit {proc.returncode}): {err}")
    if base_label in [q.upper() for q in quantizations]:
        outputs[base_label] = {
            "path": str(f16_path),
            "sha256": lineage.sha256(f16_path),
            "bytes": f16_path.stat().st_size,
        }
    _emit(
        tracker.update(
            1,
            total_gguf_steps,
            unit="steps",
            message=f"Built {f16_path.name}",
            force=True,
        )
    )

    step_done = 1
    for q_type in quantizations:
        if q_type.upper() in ("F16", "BF16"):
            continue
        if quantizer is None:
            continue
        _emit(
            tracker.update(
                step_done,
                total_gguf_steps,
                unit="steps",
                message=f"Quantizing GGUF ({q_type})…",
                force=True,
            )
        )
        q_path = out_dir / f"model-{q_type}.gguf"
        q_proc = subprocess.run(
            [str(quantizer), str(f16_path), str(q_path), q_type],
            check=False,
            capture_output=True,
            text=True,
        )
        if q_proc.returncode != 0:
            err = (q_proc.stderr or q_proc.stdout or "").strip()[-1200:]
            raise RuntimeError(f"llama-quantize ({q_type}) failed: {err}")
        outputs[q_type] = {
            "path": str(q_path),
            "sha256": lineage.sha256(q_path),
            "bytes": q_path.stat().st_size,
        }
        step_done += 1
        _emit(
            tracker.update(
                step_done,
                total_gguf_steps,
                unit="steps",
                message=f"Built model-{q_type}.gguf",
                force=True,
            )
        )

    # Export multimodal projector (mmproj) when the HF model declares a vision encoder
    mmproj_path: Path | None = None
    if _has_vision_encoder(hf_dir):
        mmproj_path = out_dir / f"mmproj-{base_label}.gguf"
        mm_proc = subprocess.run(
            [
                sys.executable,
                str(converter),
                str(hf_dir),
                "--mmproj",
                "--outfile",
                str(mmproj_path),
                "--outtype",
                base_outtype,
            ],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        if mm_proc.returncode != 0:
            err = (mm_proc.stderr or mm_proc.stdout or "").strip()[-1200:]
            raise RuntimeError(
                f"convert_hf_to_gguf.py --mmproj failed (exit {mm_proc.returncode}): {err}"
            )
        outputs["mmproj"] = {
            "path": str(mmproj_path),
            "sha256": lineage.sha256(mmproj_path),
            "bytes": mmproj_path.stat().st_size,
        }

    # Write ready-to-use Ollama Modelfile(s) alongside the GGUF outputs
    is_qwen35 = _is_qwen35_arch(hf_dir)
    mmproj_name = mmproj_path.name if mmproj_path is not None else None
    preferred_gguf = None
    for cand_q in ("Q4_K_M", "Q8_0", "F16", "BF16"):
        if cand_q in outputs:
            preferred_gguf = Path(outputs[cand_q]["path"]).name
            break
    modelfile_path: Path | None = None
    modelfile_q8_path: Path | None = None
    if preferred_gguf:
        modelfile_path = out_dir / "Modelfile"
        modelfile_path.write_text(
            _build_modelfile_text(
                preferred_gguf,
                is_qwen35=is_qwen35,
                mmproj_name=mmproj_name,
            ),
            encoding="utf-8",
            newline="\n",
        )
    if "Q8_0" in outputs and preferred_gguf != Path(outputs["Q8_0"]["path"]).name:
        modelfile_q8_path = out_dir / "Modelfile.q8_0"
        modelfile_q8_path.write_text(
            _build_modelfile_text(
                Path(outputs["Q8_0"]["path"]).name,
                is_qwen35=is_qwen35,
                mmproj_name=mmproj_name,
            ),
            encoding="utf-8",
            newline="\n",
        )

    _emit(tracker.complete(f"GGUF export complete ({len(outputs)} file(s))"))
    result: dict[str, Any] = {
        "available": True,
        "hf_dir": str(hf_dir),
        "hf_manifest": hf_manifest,
        "outputs": outputs,
        "modelfile": str(modelfile_path) if modelfile_path else None,
    }
    if modelfile_q8_path is not None:
        result["modelfile_q8_0"] = str(modelfile_q8_path)
    return result


__all__ = ["detect_llama_cpp", "export_gguf"]
