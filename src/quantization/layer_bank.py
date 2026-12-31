import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import torch
from loguru import logger
from torch import nn


_SWIN_BLOCK_RE = re.compile(r"encoder\.layers\.(\d+)\.blocks\.(\d+)")
_LAYER_RE = re.compile(r"encoder\.layer\.(\d+)")


@dataclass(frozen=True)
class LayerBank:
    meta: Dict[str, Any]
    bits: Dict[int, Dict[str, torch.Tensor]]

    @staticmethod
    def load(
        path: str,
        *,
        map_location: str | torch.device = "cpu",
        preferred_a_bits: int | None = None,
    ) -> "LayerBank":
        p = Path(path)
        if p.is_dir():
            return LayerBank._load_from_dir(p, map_location=map_location, preferred_a_bits=preferred_a_bits)

        raw = torch.load(str(p), map_location=map_location, weights_only=False)
        if not isinstance(raw, dict) or "bits" not in raw:
            raise ValueError(
                f"Invalid LayerBank file: {path}. Expected a dict with key 'bits', or a directory containing '<w>w<a>a.(safetensors|pt)'."
            )
        meta = raw.get("meta", {})
        bits = raw["bits"]
        if not isinstance(bits, dict) or not bits:
            raise ValueError(f"LayerBank.bits is empty in {path}")
        bits_typed: Dict[int, Dict[str, torch.Tensor]] = {}
        for k, v in bits.items():
            bit = int(k)
            if not isinstance(v, dict):
                raise TypeError(f"LayerBank.bits[{bit}] must be a state_dict-like dict")
            bits_typed[bit] = v
        return LayerBank(meta=meta, bits=bits_typed)

    @staticmethod
    def _load_from_dir(
        dir_path: Path,
        *,
        map_location: str | torch.device,
        preferred_a_bits: int | None,
    ) -> "LayerBank":
        """Load a LayerBank from a directory.

        Supported layout (example):
        - <dir>/3w4a.safetensors
        - <dir>/4w4a.safetensors
        - <dir>/5w4a.safetensors

        The loader parses filenames as '<w_bits>w<a_bits>a.(safetensors|pt|pth)'.
        """

        pattern = re.compile(r"^(?P<w>\d+)w(?P<a>\d+)a\.(?P<ext>safetensors|pt|pth)$")
        candidates: list[tuple[int, int, Path]] = []
        for child in sorted(dir_path.iterdir()):
            if not child.is_file():
                continue
            m = pattern.match(child.name)
            if m is None:
                continue
            w_bits = int(m.group("w"))
            a_bits = int(m.group("a"))
            candidates.append((w_bits, a_bits, child))

        if not candidates:
            raise ValueError(
                f"No LayerBank candidates found in directory: {dir_path}. "
                "Expected files like '3w4a.safetensors', '4w4a.safetensors', ..."
            )

        by_w: Dict[int, list[tuple[int, Path]]] = {}
        for w_bits, a_bits, file_path in candidates:
            by_w.setdefault(w_bits, []).append((a_bits, file_path))

        selected: Dict[int, tuple[int, Path]] = {}
        for w_bits, items in by_w.items():
            if len(items) == 1:
                selected[w_bits] = items[0]
                continue

            if preferred_a_bits is None:
                available = sorted({a for a, _ in items})
                raise ValueError(
                    f"Multiple candidates found for w_bits={w_bits} under {dir_path} (a_bits={available}). "
                    "Set quant.a_bits (or pass preferred_a_bits) to disambiguate, or remove extra files."
                )

            matched = [(a, p) for a, p in items if a == preferred_a_bits]
            if not matched:
                available = sorted({a for a, _ in items})
                raise ValueError(
                    f"No file found for w_bits={w_bits} with preferred_a_bits={preferred_a_bits} under {dir_path}. "
                    f"Available a_bits={available}."
                )
            if len(matched) > 1:
                names = [p.name for _, p in matched]
                raise ValueError(
                    f"Multiple files match w_bits={w_bits}, a_bits={preferred_a_bits} under {dir_path}: {names}"
                )
            selected[w_bits] = matched[0]

        bits: Dict[int, Dict[str, torch.Tensor]] = {}
        source_files: Dict[int, str] = {}
        a_bits_seen: set[int] = set()

        for w_bits, (a_bits, file_path) in selected.items():
            sd = _load_state_dict_from_file(file_path, map_location=map_location)
            bits[w_bits] = sd
            source_files[w_bits] = file_path.name
            a_bits_seen.add(a_bits)

        meta: Dict[str, Any] = {
            "format": "dir",
            "dir": str(dir_path),
            "source_files": source_files,
        }
        if preferred_a_bits is not None:
            meta["preferred_a_bits"] = int(preferred_a_bits)
        if len(a_bits_seen) == 1:
            meta["a_bits"] = next(iter(a_bits_seen))
        else:
            meta["a_bits_candidates"] = sorted(a_bits_seen)

        logger.info(
            "Loaded LayerBank from directory: {} (w_bits={}, a_bits={})",
            str(dir_path),
            sorted(bits),
            meta.get("a_bits", meta.get("a_bits_candidates")),
        )
        return LayerBank(meta=meta, bits=bits)


def _is_quant_module(m: nn.Module) -> bool:
    return m.__class__.__name__ in {"QuantLinear", "QuantConv2d"}


def collect_quant_module_names(model: nn.Module) -> list[str]:
    names: list[str] = []
    for name, module in model.named_modules():
        # Exit heads are loaded separately from the block bank.
        if "highway" in name:
            continue
        if _is_quant_module(module):
            names.append(name)
    if not names:
        raise RuntimeError("No quant modules (QuantLinear/QuantConv2d) found in model")
    return names


def extract_quant_substate(
    full_state_dict: Mapping[str, torch.Tensor], module_names: Iterable[str]
) -> Dict[str, torch.Tensor]:
    allowed_prefixes = tuple(f"{n}." for n in module_names)
    sub: Dict[str, torch.Tensor] = {}
    for k, v in full_state_dict.items():
        if k.startswith(allowed_prefixes):
            sub[k] = v
    if not sub:
        raise RuntimeError("Extracted empty quant substate; module name mismatch?")
    return sub


def get_module_layer_id(module_name: str, model=None) -> int | None:
    """Map a projection to its zero-based block in the flat precision vector."""
    if match := _LAYER_RE.search(module_name):
        return int(match.group(1))
    if model is not None and (match := _SWIN_BLOCK_RE.search(module_name)):
        stage, block = map(int, match.groups())
        return sum(model.config.depths[:stage]) + block
    return None


def apply_layer_bank(
    model: nn.Module,
    bank: LayerBank,
    *,
    w_bits_distribution: list[int],
    fallback_bit: int,
    modules_to_update: set[str] | None = None,
) -> None:
    """Apply a LayerBank onto a quantized skeleton model.

    The skeleton is expected to already have quant modules injected (QuantLinear/QuantConv2d).

    Mapping rule:
    - For encoder blocks, use the flat block index in w_bits_distribution
    - Else, use fallback_bit

    Raises if any targeted module keys are missing in the bank.
    """

    if fallback_bit not in bank.bits:
        raise ValueError(f"fallback_bit={fallback_bit} not found in bank bits={sorted(bank.bits)}")

    module_names = collect_quant_module_names(model)
    if modules_to_update is None:
        needed_modules = set(module_names)
    else:
        if not modules_to_update:
            raise ValueError("modules_to_update is empty")
        unknown = sorted(set(modules_to_update) - set(module_names))
        if unknown:
            preview = ", ".join(unknown[:8])
            raise ValueError(
                f"modules_to_update contains {len(unknown)} unknown module names. Example: {preview}. "
                "Collect module names via collect_quant_module_names(model)."
            )
        needed_modules = set(modules_to_update)

    module_to_bit: Dict[str, int] = {}
    for module_name in module_names:
        layer_id = get_module_layer_id(module_name, model)
        if layer_id is None:
            bit = fallback_bit
        else:
            if layer_id < 0 or layer_id >= len(w_bits_distribution):
                raise IndexError(
                    f"w_bits_distribution length={len(w_bits_distribution)} cannot index layer_id={layer_id}"
                )
            bit = int(w_bits_distribution[layer_id])
        module_to_bit[module_name] = bit

    used_bits = sorted(set(module_to_bit.values()))
    for bit in used_bits:
        if bit not in bank.bits:
            raise ValueError(f"Requested bit={bit} not found in bank bits={sorted(bank.bits)}")

    updates: Dict[str, torch.Tensor] = {}
    found_modules: set[str] = set()

    def _owner_module_name(key: str) -> str | None:
        if ".weight_quantizer." in key:
            return key.split(".weight_quantizer.", 1)[0]
        if ".input_quantizer." in key:
            return key.split(".input_quantizer.", 1)[0]
        if key.endswith(".weight") or key.endswith(".bias"):
            return key.rsplit(".", 1)[0]
        return None

    for bit in used_bits:
        bit_sd = bank.bits[bit]
        for k, v in bit_sd.items():
            owner = _owner_module_name(k)
            if owner is None:
                continue
            if owner not in needed_modules:
                continue
            if module_to_bit.get(owner) != bit:
                continue
            updates[k] = v
            found_modules.add(owner)

    missing = [m for m in needed_modules if m not in found_modules]

    if missing:
        missing_preview = ", ".join(missing[:8])
        raise RuntimeError(
            f"LayerBank missing {len(missing)} module prefixes. "
            f"Example: {missing_preview}. "
            "This usually means the bank was exported from a different model/replace_modules version."
        )

    load_result = model.load_state_dict(updates, strict=False)
    if load_result.missing_keys:
        logger.debug(f"LayerBank load missing_keys: {len(load_result.missing_keys)}")
    if load_result.unexpected_keys:
        raise RuntimeError(f"LayerBank produced unexpected keys (first 10): {load_result.unexpected_keys[:10]}")


def _load_state_dict_from_file(file_path: Path, *, map_location: str | torch.device) -> Dict[str, torch.Tensor]:
    suffix = file_path.suffix.lower()
    if suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Failed to import safetensors. Install it or export LayerBank as a .pt file instead."
            ) from e
        return load_file(str(file_path), device=str(map_location))

    if suffix in {".pt", ".pth"}:
        raw = torch.load(str(file_path), map_location=map_location, weights_only=False)
        if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
            return raw["state_dict"]
        if isinstance(raw, dict):
            return raw
        raise TypeError(f"Unsupported checkpoint format in {file_path}: expected a dict-like state_dict")

    raise ValueError(f"Unsupported LayerBank file type: {file_path}")
