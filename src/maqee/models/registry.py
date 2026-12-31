from __future__ import annotations

from typing import Any


SUPPORTED_BACKBONES = {
    "vit": "vit",
    "deit": "deit",
    "swin": "swin",
}


def normalize_backbone_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in SUPPORTED_BACKBONES:
        supported = ", ".join(sorted(SUPPORTED_BACKBONES))
        raise ValueError(f"Unsupported backbone: {name!r}. Supported backbones: {supported}.")
    return SUPPORTED_BACKBONES[key]


def build_highway_config(model_args: Any, labels_meta: dict[str, Any], bf16: bool = False):
    from models import ModelFactory

    normalize_backbone_name(model_args.backbone)
    return ModelFactory.build_config(model_args, labels_meta, bf16)


def build_highway_model(model_args: Any, config: Any, bf16: bool = False):
    from models import ModelFactory

    normalize_backbone_name(model_args.backbone)
    return ModelFactory.build_model(model_args, config, bf16)
