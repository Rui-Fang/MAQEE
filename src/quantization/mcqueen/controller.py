from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from quantization.erq.erq_modules import QuantConv2d, QuantLinear, QuantMatMul
from quantization.erq.erq_quantizer import LogSqrt2Quantizer, UniformQuantizer

from .pdq import PDQQuantizer, pdq_from_erq


@dataclass
class _BopEntry:
    name: str
    module: nn.Module
    weight_quantizer: PDQQuantizer
    activation_quantizer: PDQQuantizer
    macs_per_sample: float = 0.0


class McQueenController:
    """Owns precision/BOP accounting for ERQ modules upgraded to PDQ."""

    def __init__(self, model: nn.Module, entries: list[_BopEntry], hooks: list[torch.utils.hooks.RemovableHandle]):
        self.model = model
        self.entries = entries
        self._hooks = hooks

    def expected_bops(self) -> torch.Tensor:
        if not self.entries:
            raise RuntimeError("No McQueen-quantized operations were found")
        terms = []
        for entry in self.entries:
            if entry.macs_per_sample <= 0:
                continue
            terms.append(
                entry.weight_quantizer.effective_precision
                * entry.activation_quantizer.effective_precision
                * entry.macs_per_sample
            )
        if not terms:
            raise RuntimeError("BOPs are unavailable before the first model forward")
        return torch.stack(terms).sum()

    def fp32_bops(self) -> torch.Tensor:
        expected = self.expected_bops()
        total_macs = sum(entry.macs_per_sample for entry in self.entries if entry.macs_per_sample > 0)
        return expected.new_tensor(total_macs * 32.0 * 32.0)

    def normalized_bops(self) -> torch.Tensor:
        return self.expected_bops() / self.fp32_bops().clamp_min(1.0)

    def relative_bops_error(self, target_bits: float) -> torch.Tensor:
        target_ratio = (float(target_bits) / 32.0) ** 2
        return (self.normalized_bops() - target_ratio) / max(target_ratio, 1.0e-12)

    def target_bops_loss(self, target_bits: float) -> torch.Tensor:
        # Normalize the absolute BOP error by the target.
        return self.relative_bops_error(target_bits).abs()

    def mean_precision(self) -> torch.Tensor:
        precisions = [module.effective_precision for module in self.model.modules() if isinstance(module, PDQQuantizer)]
        if not precisions:
            raise RuntimeError("No McQueen precision parameters were found")
        return torch.stack(precisions).mean()

    def equivalent_bits(self) -> torch.Tensor:
        return 32.0 * self.normalized_bops().clamp_min(0.0).sqrt()

    def rounded_normalized_bops(self, precision_shift: float = 0.0) -> float:
        def rounded(quantizer: PDQQuantizer) -> float:
            value = float(quantizer.effective_precision.detach().cpu()) - precision_shift
            return float(round(max(quantizer.min_bits, min(quantizer.max_bits, value))))

        total_macs = sum(entry.macs_per_sample for entry in self.entries if entry.macs_per_sample > 0)
        if total_macs <= 0:
            raise RuntimeError("BOPs are unavailable before the first model forward")
        bops = sum(
            entry.macs_per_sample * rounded(entry.weight_quantizer) * rounded(entry.activation_quantizer)
            for entry in self.entries
            if entry.macs_per_sample > 0
        )
        return bops / (total_macs * 32.0 * 32.0)

    @torch.no_grad()
    def project_to_budget(self, target_bits: float) -> float:
        """Uniformly shift precisions only when rounding would exceed the target BOP budget."""
        target_ratio = (float(target_bits) / 32.0) ** 2
        if self.rounded_normalized_bops() <= target_ratio + 1.0e-12:
            return 0.0

        low, high = (
            0.0,
            max(
                module.max_bits - module.min_bits for module in self.model.modules() if isinstance(module, PDQQuantizer)
            ),
        )
        for _ in range(32):
            midpoint = (low + high) / 2.0
            if self.rounded_normalized_bops(midpoint) <= target_ratio:
                high = midpoint
            else:
                low = midpoint

        for module in self.model.modules():
            if isinstance(module, PDQQuantizer):
                # Harden the same effective precisions used for budget evaluation.
                effective = float(module.effective_precision.detach().cpu())
                projected = round(max(module.min_bits, min(module.max_bits, effective - high)))
                module.precision.fill_(float(projected))

        if self.rounded_normalized_bops() > target_ratio + 1.0e-12:
            raise RuntimeError("McQueen discrete projection failed to satisfy the requested BOP budget")
        return high

    def precision_parameters(self) -> list[nn.Parameter]:
        return [
            module.precision
            for module in self.model.modules()
            if isinstance(module, PDQQuantizer) and module.precision.requires_grad
        ]

    @torch.no_grad()
    def clamp_precisions_(self) -> None:
        """Project raw precision parameters back into their supported interval."""
        for module in self.model.modules():
            if isinstance(module, PDQQuantizer) and not module.hardened:
                module.precision.clamp_(module.min_bits, module.max_bits)

    @torch.no_grad()
    def harden(self) -> dict[str, int]:
        result = {}
        for name, module in self.model.named_modules():
            if isinstance(module, PDQQuantizer):
                result[name] = module.harden()
        return result

    def precision_report(self) -> dict[str, dict[str, float | int | bool]]:
        report = {}
        for name, module in self.model.named_modules():
            if isinstance(module, PDQQuantizer):
                report[name] = {
                    "precision": float(module.effective_precision.detach().cpu()),
                    "rounded_precision": int(
                        torch.round(module.effective_precision.detach()).clamp(module.min_bits, module.max_bits).cpu()
                    ),
                    "hardened": bool(module.hardened),
                }
        return report

    def save_precision_report(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.precision_report(), indent=2, sort_keys=True) + "\n")

    def bops_per_exit_path(self) -> dict[int, float]:
        """Return measured mixed-precision BOPs for every executable exit path."""
        exit_positions = sorted(int(layer) for layer in self.model.position_exits)
        total_layers = int(self.model.total_layers)
        layer_bops = {layer: 0.0 for layer in range(1, total_layers + 1)}
        head_bops = {layer: 0.0 for layer in exit_positions}
        final_head_bops = 0.0
        unscoped_bops = 0.0

        highway_to_layer = {int(head_index): int(layer) for layer, head_index in self.model.position_exits.items()}
        for entry in self.entries:
            if entry.macs_per_sample <= 0:
                continue
            operation_bops = float(
                (
                    entry.weight_quantizer.effective_precision
                    * entry.activation_quantizer.effective_precision
                    * entry.macs_per_sample
                )
                .detach()
                .cpu()
            )
            layer_match = re.search(r"\.encoder\.layer\.(\d+)\.", entry.name)
            highway_match = re.search(r"\.encoder\.highway\.(\d+)\.", entry.name)
            if layer_match:
                layer_bops[int(layer_match.group(1)) + 1] += operation_bops
            elif highway_match:
                head_layer = highway_to_layer[int(highway_match.group(1))]
                head_bops[head_layer] += operation_bops
            elif entry.name == "classifier" or entry.name.startswith("classifier."):
                final_head_bops += operation_bops
            else:
                unscoped_bops += operation_bops

        # Include the floating-point patch embedding in every exit cost.
        config = self.model.config
        image_size = int(config.image_size[0] if isinstance(config.image_size, (tuple, list)) else config.image_size)
        patch_size = int(config.patch_size[0] if isinstance(config.patch_size, (tuple, list)) else config.patch_size)
        patches_per_side = image_size // patch_size
        embedding_macs = (
            patches_per_side
            * patches_per_side
            * int(config.hidden_size)
            * int(config.num_channels)
            * patch_size
            * patch_size
        )
        fixed_bops = unscoped_bops + float(embedding_macs * 32 * 32)

        result: dict[int, float] = {}
        cumulative_layers = fixed_bops
        cumulative_heads = 0.0
        for layer in range(1, total_layers + 1):
            cumulative_layers += layer_bops[layer]
            if layer in head_bops:
                cumulative_heads += head_bops[layer]
                result[layer] = cumulative_layers + cumulative_heads
        result[total_layers] = cumulative_layers + cumulative_heads + final_head_bops
        return result

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


def _linear_hook(entry: _BopEntry) -> Callable:
    def hook(module: QuantLinear, inputs, output):
        x = inputs[0]
        vectors_per_sample = x[0].numel() / module.in_features
        entry.macs_per_sample = float(vectors_per_sample * module.in_features * module.out_features)

    return hook


def _conv_hook(entry: _BopEntry) -> Callable:
    def hook(module: QuantConv2d, inputs, output):
        out_per_sample = output[0].numel()
        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * module.in_channels / module.groups
        entry.macs_per_sample = float(out_per_sample * kernel_ops)

    return hook


def _matmul_hook(entry: _BopEntry) -> Callable:
    def hook(module: QuantMatMul, inputs, output):
        a, _ = inputs
        batch = max(int(a.shape[0]), 1)
        entry.macs_per_sample = float(output.numel() * a.shape[-1] / batch)

    return hook


def convert_erq_to_mcqueen(
    model: nn.Module,
    *,
    min_bits: float = 2.0,
    max_bits: float = 8.0,
) -> McQueenController:
    """Replace calibrated ERQ quantizers in-place with differentiable PDQ modules."""

    memo: dict[tuple[int, bool], PDQQuantizer] = {}

    def convert(
        old: nn.Module,
        *,
        signed: bool,
        initial_step: torch.Tensor | None = None,
    ) -> PDQQuantizer:
        if isinstance(old, PDQQuantizer):
            return old
        if not isinstance(old, (UniformQuantizer, LogSqrt2Quantizer)):
            raise TypeError(f"Expected an ERQ quantizer, got {type(old).__name__}")
        key = (id(old), signed)
        if key not in memo:
            memo[key] = pdq_from_erq(
                old,
                min_bits=min_bits,
                max_bits=max_bits,
                signed=signed,
                initial_step=initial_step,
            )
        return memo[key]

    entries: list[_BopEntry] = []
    hooks: list[torch.utils.hooks.RemovableHandle] = []
    for name, module in model.named_modules():
        if isinstance(module, (QuantLinear, QuantConv2d)):
            weight = module.weight.detach().float()
            qmax = max(2.0 ** (float(module.weight_quantizer.n_bits) - 1.0) - 1.0, 1.0)
            weight_step = weight.reshape(weight.shape[0], -1).abs().amax(dim=1) / qmax
            module.input_quantizer = convert(module.input_quantizer, signed=True)
            module.weight_quantizer = convert(
                module.weight_quantizer,
                signed=True,
                initial_step=weight_step,
            )
            module.fast_infer_enabled = False
            entry = _BopEntry(name, module, module.weight_quantizer, module.input_quantizer)
            entries.append(entry)
            hook_fn = _linear_hook(entry) if isinstance(module, QuantLinear) else _conv_hook(entry)
            hooks.append(module.register_forward_hook(hook_fn))
        elif isinstance(module, QuantMatMul):
            # Softmax probabilities use unsigned PDQ. Scores and values remain signed.
            a_is_probability = name.endswith("matmul2") or isinstance(module.quantizer_A, LogSqrt2Quantizer)
            module.quantizer_A = convert(module.quantizer_A, signed=not a_is_probability)
            module.quantizer_B = convert(module.quantizer_B, signed=True)
            entry = _BopEntry(name, module, module.quantizer_A, module.quantizer_B)
            entries.append(entry)
            hooks.append(module.register_forward_hook(_matmul_hook(entry)))

    if not entries:
        raise RuntimeError("Model contains no ERQ QuantLinear/QuantConv2d/QuantMatMul modules")
    return McQueenController(model, entries, hooks)
