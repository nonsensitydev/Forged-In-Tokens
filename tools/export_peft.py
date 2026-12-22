"""Export a native FIT LoRA/QLoRA adapter checkpoint to Hugging Face PEFT safetensors.

Examples:
  python -m tools.export_peft --checkpoint checkpoints/sft_run/step_00000100 \\
      --output exports/qwen3_thai_peft --base-repo Qwen/Qwen3-4B --revision <sha>

  python -m tools.export_peft --project my_project --checkpoint-id ckpt_sft_run_s00000100 \\
      --output exports/qwen3_thai_peft --base-repo Qwen/Qwen3-4B --revision <sha>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from fit.posttrain.peft_export import (
    UnsupportedPEFTExportError,
    export_peft_adapter,
    inspect_fit_adapter_for_peft,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.export_peft",
        description=(
            "Export a native FIT LoRA/QLoRA adapter checkpoint to Hugging Face PEFT "
            "(adapter_config.json + adapter_model.safetensors)."
        ),
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to a FIT LoRA/QLoRA adapter checkpoint directory.",
    )
    source_group.add_argument(
        "--checkpoint-id",
        type=str,
        default=None,
        help="FIT adapter checkpoint ID to resolve inside --project.",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=None,
        help="FIT project directory (required with --checkpoint-id; optional helper with --checkpoint).",
    )
    parser.add_argument(
        "--parent-checkpoint",
        type=Path,
        default=None,
        help="Optional explicit path to the imported HF parent checkpoint directory.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help=(
            "Explicit destination directory for the exported PEFT adapter "
            "(required unless --check-only is set; must not already exist)."
        ),
    )
    parser.add_argument(
        "--base-repo",
        "--base-model",
        dest="base_repo",
        type=str,
        default=None,
        help=(
            "Base Hugging Face repository ID or path for base_model_name_or_path "
            "(auto-filled from parent pretrained_manifest.json source_repo when imported from HF Hub; "
            "required when imported from a local directory)."
        ),
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Optional base repository Git revision / commit SHA recorded in adapter_config.json.",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default="auto",
        help="Output tensor dtype for adapter_model.safetensors (default: auto / preserve native).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate adapter compatibility and parent metadata without writing any files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.checkpoint_id is not None and args.project is None:
        parser.error("--project is required when using --checkpoint-id.")
    if not args.check_only and args.output is None:
        parser.error("--output is required unless --check-only is set.")

    try:
        if args.check_only:
            result = inspect_fit_adapter_for_peft(
                checkpoint_path=args.checkpoint,
                project_dir=args.project,
                checkpoint_id=args.checkpoint_id,
                parent_checkpoint_path=args.parent_checkpoint,
                base_model_name_or_path=args.base_repo,
                revision=args.revision,
                dtype=args.dtype,
            )
        else:
            result = export_peft_adapter(
                checkpoint_path=args.checkpoint,
                output_dir=args.output,
                project_dir=args.project,
                checkpoint_id=args.checkpoint_id,
                parent_checkpoint_path=args.parent_checkpoint,
                base_model_name_or_path=args.base_repo,
                revision=args.revision,
                dtype=args.dtype,
            )
    except (
        FileExistsError,
        FileNotFoundError,
        TypeError,
        UnsupportedPEFTExportError,
        ValueError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
