from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from args.config_loader import _load_with_imports
from maqee.data.registry import normalize_dataset_name
from maqee.models.registry import normalize_backbone_name
from maqee.quant.registry import normalize_quantizer_name

from .schema import ConfigSections, DataSection, ModelSection, QuantSection


def _to_plain_dict(config: DictConfig) -> dict[str, Any]:
    return OmegaConf.to_container(config, resolve=True)  # type: ignore[return-value]


def load_config(path: str | Path) -> DictConfig:
    return _load_with_imports(Path(path))


def load_sections(path: str | Path) -> ConfigSections:
    cfg = load_config(path)
    raw = _to_plain_dict(cfg)

    data_raw = raw.get("data") or {}
    model_raw = raw.get("model") or {}
    quant_raw = raw.get("quant")
    training_raw = raw.get("training") or {}

    data = DataSection(dataset_name=str(data_raw.get("dataset_name", "")))
    model = ModelSection(
        backbone=str(model_raw.get("backbone", "")),
        model_name_or_path=model_raw.get("model_name_or_path"),
        teacher_model_ckpt=model_raw.get("teacher_model_ckpt"),
        highway_type=model_raw.get("highway_type"),
        num_early_exits=model_raw.get("num_early_exits"),
        position_exits=model_raw.get("position_exits"),
    )
    quant = None
    if quant_raw is not None:
        quant = QuantSection(
            quantization_approach=str(quant_raw.get("quantization_approach", "erq")),
            w_bits=int(quant_raw.get("w_bits", 4)),
            a_bits=int(quant_raw.get("a_bits", 4)),
            mpq=bool(quant_raw.get("mpq", False)),
        )

    sections = ConfigSections(data=data, model=model, quant=quant, training=training_raw, raw=raw)
    validate_supported_scope(sections)
    return sections


def validate_supported_scope(sections: ConfigSections) -> None:
    normalize_dataset_name(sections.data.dataset_name)
    normalize_backbone_name(sections.model.backbone)
    if sections.quant is not None:
        normalize_quantizer_name(sections.quant.quantization_approach)
