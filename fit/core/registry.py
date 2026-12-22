"""Runtime extension points. Schemas and construction share one source of truth."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from importlib.metadata import entry_points
from threading import RLock
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict

T = TypeVar("T")


class StrictParams(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


@dataclass(frozen=True, slots=True)
class Plugin(Generic[T]):
    factory: Callable[..., T]
    params: type[BaseModel]
    description: str
    languages: tuple[str, ...]
    hardware: tuple[str, ...]


class PluginRegistry(Generic[T]):
    def __init__(self, kind: str):
        self.kind = kind
        self._plugins: dict[str, Plugin[T]] = {}

    def register(
        self,
        name: str,
        factory: Callable[..., T],
        params_model: type[BaseModel],
        description: str,
        *,
        languages: tuple[str, ...] = (),
        hardware: tuple[str, ...] = (),
    ) -> None:
        if not name or not description.strip() or not callable(factory):
            raise ValueError("A plugin needs a name, a factory and a description")
        if name in self._plugins:
            raise ValueError(f"Duplicate {self.kind} plugin: {name}")
        if not issubclass(params_model, BaseModel):
            raise TypeError(f"{name} requires a Pydantic parameter model")
        self._plugins[name] = Plugin(
            factory, params_model, description, tuple(languages), tuple(hardware)
        )

    def __contains__(self, name: str) -> bool:
        return name in self._plugins

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._plugins))

    def _lookup(self, name: str) -> Plugin[T]:
        try:
            return self._plugins[name]
        except KeyError:
            raise ValueError(
                f"Unknown {self.kind} plugin {name!r}. Available: {', '.join(self)}"
            ) from None

    def get(self, name: str) -> Callable[..., T]:
        return self._lookup(name).factory

    def validate(self, name: str, **raw: Any) -> dict[str, Any]:
        return self._lookup(name).params.model_validate(raw).model_dump()

    def create(self, name: str, **raw: Any) -> T:
        return self.get(name)(**self.validate(name, **raw))

    def validate_options(self, name: str, options: dict, **fixed: Any) -> dict:
        duplicate = fixed.keys() & options.keys()
        if duplicate:
            raise ValueError(f"Cannot override {sorted(duplicate)} inside {self.kind} params")
        return self.validate(name, **options, **fixed)

    def describe(self) -> list[dict]:
        return [
            {
                "name": name,
                "description": plugin.description,
                "parameters": plugin.params.model_json_schema(),
                "languages": list(plugin.languages),
                "hardware": list(plugin.hardware),
            }
            for name, plugin in sorted(self._plugins.items())
        ]


CLEANER_REGISTRY = PluginRegistry("cleaner")
TOKENIZER_REGISTRY = PluginRegistry("tokenizer")
PRETOKENIZER_REGISTRY = PluginRegistry("pretokenizer")
PACKER_REGISTRY = PluginRegistry("packer")
NORM_REGISTRY = PluginRegistry("norm")
POS_EMB_REGISTRY = PluginRegistry("pos_emb")
ATTN_REGISTRY = PluginRegistry("attention")
MLP_REGISTRY = PluginRegistry("mlp")
OPTIM_REGISTRY = PluginRegistry("optimizer")
SCHEDULE_REGISTRY = PluginRegistry("schedule")
KERNEL_REGISTRY = PluginRegistry("kernel")
SURGERY_REGISTRY = PluginRegistry("surgery")

REGISTRIES = {
    registry.kind: registry
    for registry in (
        CLEANER_REGISTRY,
        TOKENIZER_REGISTRY,
        PRETOKENIZER_REGISTRY,
        PACKER_REGISTRY,
        NORM_REGISTRY,
        POS_EMB_REGISTRY,
        ATTN_REGISTRY,
        MLP_REGISTRY,
        OPTIM_REGISTRY,
        SCHEDULE_REGISTRY,
        KERNEL_REGISTRY,
        SURGERY_REGISTRY,
    )
}

_lock = RLock()
_loaded: set[str] = set()


@cache
def load_plugins() -> None:
    """Import real implementations only. External entry points receive the registry map."""
    with _lock:
        import_module("fit.data.cleaners")
        import_module("fit.data.tokenizer_lab")
        import_module("fit.data.packer")
        import_module("fit.modeling.blocks")
        import_module("fit.modeling.kernels")
        import_module("fit.modeling.surgery")
        import_module("fit.optim.normuon")
        import_module("fit.optim.schedules")
        for ep in sorted(entry_points(group="fit.plugins"), key=lambda item: item.name):
            if ep.name not in _loaded:
                ep.load()(REGISTRIES)
                _loaded.add(ep.name)


def catalog() -> dict[str, list[dict]]:
    load_plugins()
    return {kind: registry.describe() for kind, registry in REGISTRIES.items()}
