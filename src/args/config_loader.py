"""
Configuration loading and resolution using OmegaConf.

This module provides utilities for loading YAML/JSON configuration files
with support for imports/inheritance and CLI overrides.
"""

from __future__ import annotations

import sys
import warnings
from inspect import Parameter, signature
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple, Type

from omegaconf import DictConfig, ListConfig, OmegaConf


SECTION_ALIASES = {
    "TrainingArguments": "training",
    "HighwayModelArguments": "model",
    "ModelArguments": "model",
    "BaseHighwayArguments": "model",
    "DataTrainingArguments": "data",
    "QuantArguments": "quant",
}

MAQEE_TRAINING_ARGUMENT_EXTENSIONS = {
    "overwrite_output_dir",
    "eval_dataloader_num_workers",
    "eval_dataloader_persistent_workers",
    "eval_dataloader_prefetch_factor",
}


def _section_name(cls: Type) -> str:
    """Get the config section name for a class."""
    return SECTION_ALIASES.get(cls.__name__, cls.__name__)


def _load_base_config(path: Path | None) -> DictConfig:
    """Load a config file as DictConfig."""
    if path is None:
        return OmegaConf.create({})
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return OmegaConf.load(str(path))


def _normalize_imports_field(value: Any) -> List[str]:
    """Normalize the imports field to a list of strings."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    elif isinstance(value, ListConfig):
        return [str(v) for v in value]
    return [str(value)]


def _strip_imports(cfg: DictConfig) -> DictConfig:
    """Return a shallow copy without the `imports` key."""
    data = {k: cfg[k] for k in cfg.keys() if k != "imports"}
    return OmegaConf.create(data)


def _validate_imports(current_path: Path, imports: List[str]) -> None:
    if not imports:
        return

    if current_path.name == "shared.yaml":
        raise ValueError(f"{current_path} must not declare `imports`.")

    if len(imports) != 1:
        raise ValueError(
            f"{current_path} must import exactly one file (./shared.yaml); got {imports!r}."
        )

    raw = imports[0]
    if raw not in {"shared.yaml", "./shared.yaml"}:
        raise ValueError(f"{current_path} can only import ./shared.yaml; got {raw!r}.")


def _load_with_imports(path: Path | None, visited: Set[Path] | None = None) -> DictConfig:
    """Merge the optional sibling shared.yaml before applying file-specific values."""
    if path is None:
        return OmegaConf.create({})

    path = path.resolve()
    if visited is None:
        visited = set()
    if path in visited:
        return OmegaConf.create({})
    visited.add(path)

    base_cfg = _load_base_config(path)
    if not isinstance(base_cfg, DictConfig):
        return base_cfg

    imports = _normalize_imports_field(base_cfg.get("imports"))
    _validate_imports(path, imports)
    merged_from_imports: DictConfig = OmegaConf.create({})
    for rel in imports:
        imp_path = (path.parent / rel).resolve()
        imp_cfg = _load_with_imports(imp_path, visited)
        merged_from_imports = OmegaConf.merge(merged_from_imports, imp_cfg)

    current_no_imports = _strip_imports(base_cfg)
    return OmegaConf.merge(merged_from_imports, current_no_imports)


def _to_kwargs(conf: DictConfig | Dict[str, Any]) -> Dict[str, Any]:
    """Convert OmegaConf to plain dict."""
    return OmegaConf.to_container(conf or {}, resolve=True)  # type: ignore[return-value]


def _instantiate_args(cls: Type, kwargs: Dict[str, Any]):
    """Instantiate an argument class, preserving repo-local TrainingArguments extensions."""
    sig = signature(cls)
    accepts_kwargs = any(p.kind == Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_kwargs:
        return cls(**kwargs)

    supported = {k: v for k, v in kwargs.items() if k in sig.parameters}
    extra = {k: v for k, v in kwargs.items() if k not in sig.parameters}
    obj = cls(**supported)

    if extra and cls.__name__ == "TrainingArguments":
        unsupported = {k: v for k, v in extra.items() if k not in MAQEE_TRAINING_ARGUMENT_EXTENSIONS}
        if unsupported:
            unexpected = ", ".join(sorted(unsupported))
            raise TypeError(f"{cls.__name__} got unexpected config key(s): {unexpected}")
        for key, value in extra.items():
            setattr(obj, key, value)
        warnings.warn(
            f"{cls.__name__} does not accept config keys {sorted(extra)}; "
            "preserving them as MAQEE runtime attributes.",
            stacklevel=2,
        )
    elif extra:
        unexpected = ", ".join(sorted(extra))
        raise TypeError(f"{cls.__name__} got unexpected config key(s): {unexpected}")

    return obj


def load_and_resolve_config(parser_classes: Tuple[Type, ...], default_config_path: str | None):
    """Resolve shared defaults, the selected config and dotted CLI overrides, in that order."""
    argv = list(sys.argv)
    cfg_path: Path | None = None

    if len(argv) > 1 and any(argv[1].endswith(suf) for suf in (".yaml", ".yml", ".json")):
        cfg_path = Path(argv[1])
        sys.argv = [argv[0]] + argv[2:]
    elif default_config_path is not None:
        cfg_path = Path(default_config_path)

    base = _load_with_imports(cfg_path)

    cli = OmegaConf.from_cli(sys.argv[1:])
    merged: DictConfig = OmegaConf.merge(base, cli)

    args_list = []
    for cls in parser_classes:
        key = _section_name(cls)
        section = merged.get(key, {}) if isinstance(merged, DictConfig) else {}
        kwargs = _to_kwargs(section)
        obj = _instantiate_args(cls, kwargs)
        args_list.append(obj)

    return tuple(args_list), merged
