from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DataSection:
    dataset_name: str


@dataclass(frozen=True)
class ModelSection:
    backbone: str
    model_name_or_path: str | None = None
    teacher_model_ckpt: str | None = None
    highway_type: str | None = None
    num_early_exits: int | None = None
    position_exits: str | None = None


@dataclass(frozen=True)
class QuantSection:
    quantization_approach: str = "erq"
    w_bits: int = 4
    a_bits: int = 4
    mpq: bool = False


@dataclass(frozen=True)
class ConfigSections:
    data: DataSection
    model: ModelSection
    quant: QuantSection | None = None
    training: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
