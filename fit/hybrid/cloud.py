"""Run a saved FIT plan. Cloud jobs never read the local Parquet directory."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from fit.hybrid.prepare import atomic
from fit.hybrid.storage import Store, verify

# Only allow training architecture options here. The smoke configuration may
# also contain machine-local paths that must not travel to the remote worker.
ARCH_FIELDS = frozenset(
    (
        "loop_count",
        "loop_start_layer",
        "loop_end_layer",
        "loop_gate",
        "loop_step_embedding",
        "mtp_num_predict",
        "mtp_loss_weight",
    )
)


def smoke_architecture(root):
    from fit.config.composer import load_config
    from fit.core.lineage import sha256
    from fit.hybrid.train import configuration, recipe_path

    plan = json.loads((root / "smoke/plan.json").read_bytes())
    recipe = recipe_path()
    exported = root / "smoke/export/config.resolved.yaml"
    if not exported.is_file():
        if plan.get("config") == sha256(recipe):
            return {}
        raise ValueError("Missing resolved model settings for the local smoke run.")
    model = load_config(exported).model
    ref = configuration(recipe).model
    changes = {k: v for k, v in model.model_dump().items() if getattr(ref, k) != v}
    if changes.keys() - ARCH_FIELDS:
        raise ValueError("The remote recipe does not match the local smoke model.")
    return changes


def cloud_recipe(work, options):
    import yaml

    from fit.hybrid.train import configuration, recipe_path

    if not isinstance(options, dict) or options.keys() - ARCH_FIELDS:
        raise ValueError("Unexpected remote model settings")
    recipe = recipe_path()
    if not options:
        return recipe
    data = yaml.safe_load(recipe.read_text("utf8"))
    data["model"].update(options)
    path = work / "cloud-recipe.yaml"
    path.write_bytes(yaml.safe_dump(data, sort_keys=True).encode())
    configuration(path)  # Validate types and loop bounds before launching.
    return path


def upload(root, token=None, expected=None):
    verify(root)
    plan = json.loads((root / "cloud.json").read_bytes())
    uri = plan["provider"] + "://" + plan["location"]
    if expected and expected != uri:
        raise ValueError("Cloud settings changed")
    architecture = smoke_architecture(root)
    storage = Store(uri, token=token)
    storage.upload(root / "bulk")
    with TemporaryDirectory() as directory:
        settings = Path(directory) / "plan.json"
        atomic(
            settings, {"stack": plan["stack"], "hours": plan["hours"], "architecture": architecture}
        )
        storage.put("plan.json", settings)


def launch(uri, work, export=False, gpu=False):
    work.mkdir(parents=True, exist_ok=True)
    plan = work / "plan.json"
    Store(uri).read("plan.json", plan)
    config = json.loads(plan.read_bytes())
    stack = config["stack"]
    hours = float(config["hours"])
    if stack not in ("xla", "jax") or not 0.1 <= hours <= 45:
        raise ValueError("Invalid FIT plan")
    args = [
        sys.executable,
        "-m",
        "fit.hybrid.train",
        "--config",
        str(cloud_recipe(work, config.get("architecture", {}))),
        "--phase",
        "bulk",
        "--data",
        str(work / "cache"),
        "--run",
        str(work / "run"),
        "--device",
        "cuda:0" if gpu else stack,
        "--storage",
        uri,
        "--resume",
        "--hours",
        str(hours),
    ]
    if export:
        args.append("--export-only")
    subprocess.run(args, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    tasks = parser.add_subparsers(dest="action", required=True)
    tasks.add_parser("upload").add_argument("--root", type=Path, required=True)
    for name in ("train", "export"):
        p = tasks.add_parser(name)
        p.add_argument("--storage", required=True)
        p.add_argument("--work", type=Path, default=Path("fit-work"))
        p.add_argument(
            "--gpu", action="store_true", help="Use CUDA:0 on a rented GPU instead of TPU"
        )
    args = parser.parse_args()
    if args.action == "upload":
        from fit.hybrid.activity import track

        with track(args.root / "bulk", "upload"):
            upload(args.root)
    else:
        launch(args.storage, args.work, args.action == "export", args.gpu)
