"""Ship built Studio assets when available. A headless source install needs no Node.js."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class StudioAssets(BuildHookInterface):
    def initialize(self, version, build_data):
        recipe = Path(self.root) / "configs" / "thai470.yaml"
        build_data["force_include"][str(recipe)] = "fit/hybrid/thai470.yaml"
        dist = Path(self.root) / "ui" / "dist"
        if (dist / "index.html").is_file():
            build_data["force_include"][str(dist)] = "fit/ui_dist"
