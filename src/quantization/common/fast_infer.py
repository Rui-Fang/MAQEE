from __future__ import annotations

import inspect
from typing import Callable

import torch

from .utils import qkv_projections


def _supports_kwargs(fn: Callable, required: set[str]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False

    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return required.issubset(set(params.keys()))


def _module_parameters_are_frozen(module: torch.nn.Module) -> bool:
    """Return whether a cached module is safe to use during training.

    Cached weights and biases are detached from autograd.  This is safe only
    when every parameter owned directly by the module is frozen.  Gradients
    with respect to the module input still flow through ``F.linear``/``conv2d``.
    """

    parameters = tuple(module.parameters(recurse=False))
    return bool(parameters) and all(not parameter.requires_grad for parameter in parameters)


def _clear_fused_qkv_caches(model: torch.nn.Module) -> None:
    for module in model.modules():
        module.__dict__.pop("_cached_qkv_weight", None)
        module.__dict__.pop("_cached_qkv_bias", None)
        module.__dict__.pop("_cached_qkv_splits", None)


def _sync_fused_qkv_caches(model: torch.nn.Module) -> int:
    """Build one concatenated cached projection for frozen Q/K/V modules."""
    _clear_fused_qkv_caches(model)
    cached = 0
    for module in model.modules():
        projections = qkv_projections(module)
        if any(projection is None for projection in projections):
            continue
        if not all(bool(getattr(projection, "fast_infer_enabled", False)) for projection in projections):
            continue
        weights = tuple(getattr(projection, "_cached_qweight", None) for projection in projections)
        if not all(torch.is_tensor(weight) for weight in weights):
            continue
        if len({int(weight.shape[1]) for weight in weights}) != 1:
            continue

        biases = tuple(getattr(projection, "_cached_bias", None) for projection in projections)
        if any(bias is None for bias in biases) and not all(bias is None for bias in biases):
            continue
        module._cached_qkv_weight = torch.cat(weights, dim=0).contiguous()
        module._cached_qkv_bias = torch.cat(biases, dim=0).contiguous() if biases[0] is not None else None
        module._cached_qkv_splits = tuple(int(weight.shape[0]) for weight in weights)
        cached += 1
    return cached


def enable_fast_infer(
    model: torch.nn.Module,
    device: torch.device | None,
    *,
    offload_fp_weight: bool = False,
    set_eval: bool = True,
    move_to_device: bool = True,
    require_weight_quant_enabled: bool = False,
) -> int:
    """Enable fast inference mode for quantized modules that implement a compatible backend.

    A module is considered compatible if it defines `prepare_fast_infer(device=..., offload_fp_weight=...)`.

    Returns the number of modules enabled.
    """

    if set_eval:
        model.eval()
    if move_to_device and device is not None:
        model.to(device)

    enabled = 0

    def _enable(m: torch.nn.Module):
        nonlocal enabled
        if require_weight_quant_enabled and hasattr(m, "use_weight_quant"):
            if not bool(m.use_weight_quant):
                return

        fn = getattr(m, "prepare_fast_infer", None)
        if fn is None or not callable(fn):
            return
        if not _supports_kwargs(fn, {"device", "offload_fp_weight"}):
            return

        fn(device=device, offload_fp_weight=offload_fp_weight)
        enabled += 1

    with torch.no_grad():
        model.apply(_enable)
        _sync_fused_qkv_caches(model)

    return enabled


def disable_fast_infer(model: torch.nn.Module, device: torch.device | None = None) -> int:
    """Disable fast inference mode for compatible quantized modules.

    A module is considered compatible if it defines `reset_fast_infer(device=...)`.

    Returns the number of modules reset.
    """

    reset = 0

    def _disable(m: torch.nn.Module):
        nonlocal reset
        fn = getattr(m, "reset_fast_infer", None)
        if fn is None or not callable(fn):
            return
        if not _supports_kwargs(fn, {"device"}):
            return

        fn(device=device)
        reset += 1

    with torch.no_grad():
        model.apply(_disable)
        _clear_fused_qkv_caches(model)

    return reset


def enable_fast_infer_for_frozen_modules(
    model: torch.nn.Module,
    device: torch.device | None,
    *,
    offload_fp_weight: bool = False,
    require_weight_quant_enabled: bool = True,
) -> int:
    """Enable fast_infer only for modules whose `weight.requires_grad == False`.

    Intended for training regimes where part of the network is frozen.

    Constraints:
    - Only modules implementing `prepare_fast_infer(device=..., offload_fp_weight=...)` are touched.

    Returns the number of modules enabled.
    """

    enabled = 0

    def _maybe_enable(m: torch.nn.Module):
        nonlocal enabled

        w = getattr(m, "weight", None)
        if not torch.is_tensor(w) or not _module_parameters_are_frozen(m):
            return

        if require_weight_quant_enabled and hasattr(m, "use_weight_quant"):
            if not bool(m.use_weight_quant):
                return

        fn = getattr(m, "prepare_fast_infer", None)
        if fn is None or not callable(fn):
            return
        if not _supports_kwargs(fn, {"device", "offload_fp_weight"}):
            return

        fn(device=device, offload_fp_weight=False)
        enabled += 1

    with torch.no_grad():
        model.apply(_maybe_enable)
        _sync_fused_qkv_caches(model)

    return enabled


def disable_fast_infer_for_frozen_modules(model: torch.nn.Module, device: torch.device | None = None) -> int:
    """Disable fast_infer only for modules whose `weight.requires_grad == False`.

    Returns the number of modules reset.
    """

    reset = 0

    def _maybe_reset(m: torch.nn.Module):
        nonlocal reset

        w = getattr(m, "weight", None)
        if not torch.is_tensor(w):
            return
        if bool(getattr(w, "requires_grad", True)):
            return

        fn = getattr(m, "reset_fast_infer", None)
        if fn is None or not callable(fn):
            return
        if not _supports_kwargs(fn, {"device"}):
            return

        fn(device=device)
        reset += 1

    with torch.no_grad():
        model.apply(_maybe_reset)
        _clear_fused_qkv_caches(model)

    return reset


def sync_fast_infer_to_frozen_state(
    model: torch.nn.Module,
    device: torch.device | None,
    *,
    require_weight_quant_enabled: bool = True,
) -> tuple[int, int]:
    """Sync fast_infer state with current frozen/trainable state.

    - For frozen modules: enable fast_infer
    - For trainable modules: reset fast_infer (avoid stale cached weights)

    Only touches modules implementing the compatible backend methods.

    Returns (enabled_count, reset_count).
    """

    enabled = 0
    reset = 0

    def _sync(m: torch.nn.Module):
        nonlocal enabled, reset

        w = getattr(m, "weight", None)
        if not torch.is_tensor(w):
            return

        is_frozen = _module_parameters_are_frozen(m)
        if is_frozen:
            if require_weight_quant_enabled and hasattr(m, "use_weight_quant"):
                if not bool(m.use_weight_quant):
                    return

            fn = getattr(m, "prepare_fast_infer", None)
            if fn is None or not callable(fn):
                return
            if not _supports_kwargs(fn, {"device", "offload_fp_weight"}):
                return

            fn(device=device, offload_fp_weight=False)
            enabled += 1
            return

        fn = getattr(m, "reset_fast_infer", None)
        if fn is None or not callable(fn):
            return
        if not _supports_kwargs(fn, {"device"}):
            return

        fn(device=device)
        reset += 1

    with torch.no_grad():
        model.apply(_sync)
        _sync_fused_qkv_caches(model)

    return enabled, reset


def sync_trainable_weight_caches(model: torch.nn.Module) -> tuple[int, int]:
    """Prepare STE caches for trainable quantized weights and clear stale ones."""

    enabled = 0
    reset = 0

    def _sync(module: torch.nn.Module) -> None:
        nonlocal enabled, reset
        weight = getattr(module, "weight", None)
        prepare = getattr(module, "prepare_train_weight_cache", None)
        clear = getattr(module, "reset_train_weight_cache", None)
        if not torch.is_tensor(weight) or not callable(prepare) or not callable(clear):
            return
        should_cache = (
            bool(weight.requires_grad)
            and bool(getattr(module, "use_weight_quant", False))
            and not bool(getattr(module, "fast_infer_enabled", False))
        )
        if should_cache:
            if not bool(getattr(module, "train_weight_cache_enabled", False)):
                enabled += int(bool(prepare()))
        elif bool(getattr(module, "train_weight_cache_enabled", False)):
            clear()
            reset += 1

    model.apply(_sync)
    return enabled, reset


@torch.no_grad()
def refresh_trainable_weight_caches(model: torch.nn.Module) -> int:
    """Refresh every enabled trainable cache after an optimizer update."""

    refreshed = 0
    for module in model.modules():
        if not bool(getattr(module, "train_weight_cache_enabled", False)):
            continue
        refresh = getattr(module, "refresh_train_weight_cache", None)
        if callable(refresh):
            refreshed += int(bool(refresh()))
    return refreshed


def disable_trainable_weight_caches(model: torch.nn.Module) -> int:
    """Disable all trainable STE weight caches."""

    reset = 0
    for module in model.modules():
        if not bool(getattr(module, "train_weight_cache_enabled", False)):
            continue
        clear = getattr(module, "reset_train_weight_cache", None)
        if callable(clear):
            clear()
            reset += 1
    return reset
