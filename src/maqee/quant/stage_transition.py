from __future__ import annotations

import copy
import json
import os
import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from transformers.trainer_utils import get_last_checkpoint

from quantization.common.utils import qkv_projections

from maqee.quant.layer_bank import LayerBank, apply_layer_bank
from maqee.quant.state import layernorm_scale_reparameterization_hf, set_quant_state
from maqee.search.mpq import (
    compute_changed_quant_modules,
    load_prev_checkpoint_excluding_changed,
    reset_all_input_quantizers_inited,
)


@dataclass(frozen=True)
class QuantCheckpointSource:
    state_dict: dict[str, torch.Tensor]
    quant_args: Any
    w_bits: int
    a_bits: int
    path: str | None = None


@dataclass(frozen=True)
class MpqWarmStart:
    state_dict: dict[str, torch.Tensor] | None = None
    bitwidth: list[int] | None = None

    @property
    def available(self) -> bool:
        return self.state_dict is not None and self.bitwidth is not None


@dataclass(frozen=True)
class MpqCheckpointSource:
    """An already-materialized model whose quantization layout exactly matches a stage."""

    state_dict: dict[str, torch.Tensor]
    path: str
    purpose: str

    def __post_init__(self) -> None:
        if self.purpose not in {"quantized_init", "trainer_resume"}:
            raise ValueError(f"Unsupported MPQ checkpoint purpose: {self.purpose!r}")


_STAGE_MANIFEST = "quant_stage_manifest.json"
_REQUIRED_TRAINER_CHECKPOINT_FILES = (
    "model.safetensors",
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
)


def write_mpq_stage_manifest(
    *,
    stage_output_dir: str,
    round_index: int,
    w_bits: list[int],
    a_bits: int,
    quantization_approach: str,
) -> None:
    """Persist the quantization layout needed to validate exact-stage resumes."""
    manifest = {
        "format_version": 2,
        "round": int(round_index),
        "quantization_approach": str(quantization_approach).lower(),
        "w_bits": [int(bit) for bit in w_bits],
        "a_bits": int(a_bits),
    }
    output = Path(stage_output_dir)
    output.mkdir(parents=True, exist_ok=True)
    temp_path = output / f"{_STAGE_MANIFEST}.tmp"
    final_path = output / _STAGE_MANIFEST
    temp_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_path, final_path)


def resolve_mpq_trainer_checkpoint(
    *,
    stage_output_dir: str,
    expected_round: int,
    expected_w_bits: list[int],
    explicit_checkpoint: str | None,
) -> str | None:
    """Find a complete checkpoint belonging to this exact MPQ stage.

    A Trainer checkpoint is valid only when it is inside ``stage_output_dir``,
    contains model + optimizer state, and its parent stage metadata matches the
    requested MPQ round and bit allocation.
    """
    stage_path = Path(stage_output_dir).resolve()
    candidate: Path | None = None
    if explicit_checkpoint:
        requested = Path(explicit_checkpoint).resolve()
        if requested.is_dir():
            candidate = requested
        else:
            logger.warning(
                "Requested MPQ Trainer checkpoint {} does not exist; falling forward to the latest complete "
                "checkpoint in {}.",
                requested,
                stage_path,
            )

    if candidate is None:
        last_checkpoint = get_last_checkpoint(str(stage_path)) if stage_path.is_dir() else None
        if last_checkpoint is not None:
            candidate = Path(last_checkpoint).resolve()

    if candidate is None:
        return None
    if candidate.parent != stage_path:
        raise ValueError(
            "Refusing to resume a Trainer checkpoint from a different MPQ stage: "
            f"checkpoint={candidate}, expected_parent={stage_path}"
        )

    missing = [name for name in _REQUIRED_TRAINER_CHECKPOINT_FILES if not (candidate / name).is_file()]
    if missing:
        raise RuntimeError(f"Incomplete Trainer checkpoint {candidate}: missing {missing}")

    _validate_mpq_stage_layout(
        stage_output_dir=stage_path,
        expected_round=expected_round,
        expected_w_bits=expected_w_bits,
    )
    return str(candidate)


def _validate_mpq_stage_layout(
    *,
    stage_output_dir: Path,
    expected_round: int,
    expected_w_bits: list[int],
) -> None:
    expected = [int(bit) for bit in expected_w_bits]
    manifest_path = stage_output_dir / _STAGE_MANIFEST
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_round = int(manifest["round"])
        actual_bits = [int(bit) for bit in manifest["w_bits"]]
        if actual_round != int(expected_round) or actual_bits != expected:
            raise ValueError(
                "MPQ stage manifest does not match requested layout: "
                f"manifest_round={actual_round}, requested_round={expected_round}, "
                f"manifest_bits={actual_bits}, requested_bits={expected}"
            )
        return

    architecture_path = stage_output_dir / "arch_pre_train.txt"
    if architecture_path.is_file():
        match = re.search(
            r"^bitwidth_distribution=\[([0-9,\s]+)\]$",
            architecture_path.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
        if match:
            actual_bits = [int(item.strip()) for item in match.group(1).split(",")]
            if actual_bits != expected:
                raise ValueError(
                    "MPQ stage architecture does not match requested layout: "
                    f"checkpoint_bits={actual_bits}, requested_bits={expected}"
                )
            return

    raise RuntimeError(
        f"Cannot verify quantization layout for Trainer checkpoint under {stage_output_dir}; "
        f"missing {_STAGE_MANIFEST} and parseable arch_pre_train.txt"
    )


def materialize_spq_stage(
    *,
    base_fp_model,
    quantization_manager,
    stage_quant_args,
    stage_output_dir: str,
    source: QuantCheckpointSource | None = None,
):
    """Build the quantized model for one SPQ stage.

    The stage may start from FP weights, directly load a matching quantized checkpoint,
    or recover trained weights from a previous quantized checkpoint before re-quantizing.
    """
    if source is None:
        logger.info("Starting quantization from FP model anchor.")
        return quantization_manager.apply_quantization(
            model=copy.deepcopy(base_fp_model),
            quant_args=stage_quant_args,
            arch_output_dir=stage_output_dir,
        )

    if source.path is not None:
        logger.info(f"Loading source quantized checkpoint from {source.path}")
    source_layout = _quantization_layout(source.quant_args)
    target_layout = _quantization_layout(stage_quant_args)
    logger.info("SPQ source layout={} target layout={}", source_layout, target_layout)

    state_dict = dict(source.state_dict)
    if source_layout != target_layout:
        logger.info("Quantization layout changed; running ERQ re-quantization.")
        return quantization_manager.re_quantize_model(
            copy.deepcopy(base_fp_model),
            state_dict,
            stage_quant_args,
            source.quant_args,
            arch_output_dir=stage_output_dir,
        )

    logger.info("Quantization layout is identical; loading checkpoint without ERQ.")
    return quantization_manager.load_quantized_model(
        copy.deepcopy(base_fp_model),
        state_dict,
        stage_quant_args,
    )


def _quantization_layout(quant_args: Any) -> tuple:
    """Return the W/A layout identity used to decide load versus re-quantize."""
    mpq = bool(getattr(quant_args, "mpq", False))
    if mpq:
        w_distribution = tuple(int(bit) for bit in quant_args.get_precision_list("w"))
        a_distribution = tuple(int(bit) for bit in quant_args.get_precision_list("a"))
    else:
        w_distribution = (int(quant_args.w_bits),)
        a_distribution = (int(quant_args.a_bits),)
    return (
        str(getattr(quant_args, "quantization_approach", "")).lower(),
        w_distribution,
        a_distribution,
    )


def materialize_mpq_stage(
    *,
    base_fp_model,
    quantization_manager,
    current_stage_quant_args,
    stage_output_dir: str,
    training_args,
    quant_args,
    next_stage_bitwidth: list[int],
    layer_bank: LayerBank | None,
    warm_start: MpqWarmStart,
    checkpoint_source: MpqCheckpointSource | None = None,
):
    """Build the quantized model for one MPQ round.

    This centralizes the stage-transition invariants: LayerBank assembly must apply
    ERQ reparameterization before loading bank tensors, while non-bank transitions
    rebuild from the FP anchor and optionally warm-start unchanged quant modules.
    """
    if checkpoint_source is not None:
        logger.info(
            "Loading exact-layout MPQ checkpoint ({}) from {}; skipping ERQ, warm-start, and activation "
            "recalibration.",
            checkpoint_source.purpose,
            checkpoint_source.path,
        )
        checkpoint_model = quantization_manager.load_quantized_model(
            copy.deepcopy(base_fp_model),
            dict(checkpoint_source.state_dict),
            current_stage_quant_args,
        )
        _validate_loaded_checkpoint_layout(
            model=checkpoint_model,
            source=checkpoint_source,
        )
        return checkpoint_model

    if layer_bank is not None:
        return _materialize_mpq_from_layer_bank(
            base_fp_model=base_fp_model,
            quantization_manager=quantization_manager,
            current_stage_quant_args=current_stage_quant_args,
            training_args=training_args,
            quant_args=quant_args,
            next_stage_bitwidth=next_stage_bitwidth,
            layer_bank=layer_bank,
            warm_start=warm_start,
        )

    return _materialize_mpq_from_anchor(
        base_fp_model=base_fp_model,
        quantization_manager=quantization_manager,
        current_stage_quant_args=current_stage_quant_args,
        stage_output_dir=stage_output_dir,
        training_args=training_args,
        next_stage_bitwidth=next_stage_bitwidth,
        warm_start=warm_start,
    )


def _materialize_mpq_from_layer_bank(
    *,
    base_fp_model,
    quantization_manager,
    current_stage_quant_args,
    training_args,
    quant_args,
    next_stage_bitwidth: list[int],
    layer_bank: LayerBank,
    warm_start: MpqWarmStart,
):
    logger.info("Assembling MPQ stage from LayerBank.")
    injected = quantization_manager.apply_injection(copy.deepcopy(base_fp_model))
    next_stage_model = quantization_manager.replace_modules(injected, current_stage_quant_args)

    _maybe_apply_erq_reparameterization_for_layer_bank(
        model=next_stage_model,
        base_fp_model=base_fp_model,
        quantization_manager=quantization_manager,
        current_stage_quant_args=current_stage_quant_args,
        training_args=training_args,
    )

    changed_modules = _warm_start_unchanged_modules(
        model=next_stage_model,
        warm_start=warm_start,
        next_stage_bitwidth=next_stage_bitwidth,
        label="Warm-start enabled",
    )

    apply_layer_bank(
        next_stage_model,
        layer_bank,
        w_bits_distribution=list(next_stage_bitwidth),
        fallback_bit=int(current_stage_quant_args.w_bits),
        modules_to_update=changed_modules,
    )
    next_stage_model = next_stage_model.to(training_args.device)

    if os.getenv("MAQEE_LAYER_BANK_RESET_INPUT", "0") == "1":
        reset_modules = reset_all_input_quantizers_inited(model=next_stage_model)
        logger.info(f"Reset input_quantizer.inited for {len(reset_modules)} modules (activation recalibration enabled).")

    set_quant_state(next_stage_model, input_quant=True, weight_quant=True)
    _assert_layer_bank_model_healthy(
        model=next_stage_model,
        quantization_manager=quantization_manager,
    )

    return next_stage_model


def _materialize_mpq_from_anchor(
    *,
    base_fp_model,
    quantization_manager,
    current_stage_quant_args,
    stage_output_dir: str,
    training_args,
    next_stage_bitwidth: list[int],
    warm_start: MpqWarmStart,
):
    logger.info("Quantizing MPQ stage from FP anchor.")
    next_stage_model = quantization_manager.apply_quantization(
        model=copy.deepcopy(base_fp_model),
        quant_args=current_stage_quant_args,
        arch_output_dir=stage_output_dir,
    )

    warm_start_behavior = str(
        getattr(current_stage_quant_args, "re_quantize_behavior", "recover_all")
    ).lower()
    warm_start_behavior = {
        "none": "fp_anchor",
        "all": "recover_all",
        "highway": "recover_highway",
    }.get(warm_start_behavior, warm_start_behavior)
    if warm_start_behavior == "fp_anchor":
        changed_modules = None
        logger.info(
            "FP-anchor transition: keeping the internally consistent fresh ERQ "
            "model; previous-stage QAT state is not loaded."
        )
    else:
        changed_modules = _warm_start_unchanged_modules(
            model=next_stage_model,
            warm_start=warm_start,
            next_stage_bitwidth=next_stage_bitwidth,
            label="Warm-start enabled (no layer bank)",
        )
    if changed_modules:
        _recalibrate_changed_weight_quantizers(
            model=next_stage_model,
            changed_modules=changed_modules,
        )

    if bool(getattr(current_stage_quant_args, "post_erq_recalibration", True)):
        reset_modules = reset_all_input_quantizers_inited(model=next_stage_model)
        logger.info(
            "Reset input_quantizer.inited for {} modules; explicitly recalibrating on the fixed ERQ batch.",
            len(reset_modules),
        )
        _recalibrate_input_quantizers(
            model=next_stage_model,
            quantization_manager=quantization_manager,
            training_args=training_args,
            reset_modules=reset_modules,
        )
    else:
        logger.info(
            "Skipping post-ERQ activation reset/recalibration "
            "(quant.post_erq_recalibration=false)."
        )
    return next_stage_model


def _recalibrate_changed_weight_quantizers(
    *,
    model: torch.nn.Module,
    changed_modules: set[str],
) -> None:
    """Recalibrate new-bit weight quantizers against recovered QAT weights."""
    modules = dict(model.named_modules())
    recalibrated: list[str] = []
    for name in sorted(changed_modules):
        module = modules.get(name)
        if module is None:
            raise RuntimeError(f"Changed quant module not found during weight recalibration: {name}")
        weight = getattr(module, "weight", None)
        quantizer = getattr(module, "weight_quantizer", None)
        if not torch.is_tensor(weight) or quantizer is None:
            raise RuntimeError(
                f"Changed quant module lacks weight/weight_quantizer during recalibration: {name}"
            )
        n_bits = int(getattr(quantizer, "n_bits"))
        quantizer.reset_bits(n_bits)
        quantizer.calibrate(weight.detach())
        inited = getattr(quantizer, "inited", None)
        if inited is None or not bool(torch.as_tensor(inited).detach().all().cpu()):
            raise RuntimeError(f"Weight quantizer remained uninitialized after recalibration: {name}")
        recalibrated.append(name)

    logger.info(
        "Recalibrated {} changed weight quantizers against recovered QAT weights.",
        len(recalibrated),
    )


def _recalibrate_input_quantizers(
    *,
    model,
    quantization_manager,
    training_args,
    reset_modules: list[str],
) -> None:
    """Calibrate reset activation quantizers before a Trainer batch is consumed.

    MPQ warm-start can restore activation scales from the preceding bit allocation.
    Resetting ``inited`` is necessary, but leaving calibration to the first augmented
    training batch makes the resulting scales depend on data order. Reuse the ERQ
    manager's fixed calibration tensors instead.
    """
    if not reset_modules:
        return

    device = torch.device(getattr(training_args, "device", quantization_manager.device))
    calib_x = quantization_manager.calib_data.to(device, non_blocking=True)
    calib_y_cpu = getattr(quantization_manager, "calib_target", None)
    calib_y = None if calib_y_cpu is None else calib_y_cpu.to(device, non_blocking=True)

    model.to(device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), model.early_exit_disabled():
            model.forward_for_calibration(calib_x, calib_y)
        _synchronize_shared_qkv_input_quantizers(model)
    finally:
        model.train(was_training)

    still_uninitialized: list[str] = []
    modules = dict(model.named_modules())
    for name in reset_modules:
        module = modules.get(name)
        quantizer = getattr(module, "input_quantizer", None)
        inited = getattr(quantizer, "inited", None)
        if inited is None or not bool(torch.as_tensor(inited).detach().all().cpu()):
            still_uninitialized.append(name)
    if still_uninitialized:
        raise RuntimeError(
            "Explicit activation recalibration did not initialize all reset quantizers: "
            f"{still_uninitialized[:20]}"
        )

    logger.info(
        "Explicit activation recalibration completed: {} modules, {} fixed samples.",
        len(reset_modules),
        int(calib_x.shape[0]),
    )


def _synchronize_shared_qkv_input_quantizers(model: torch.nn.Module) -> None:
    """Copy the active query qparams into inactive K/V buffers after shared QKV calibration."""
    for module in model.modules():
        projections = qkv_projections(module)
        if any(projection is None for projection in projections):
            continue
        if not all(bool(getattr(projection, "_share_qkv_input_quant", False)) for projection in projections):
            continue
        query_quantizer = getattr(projections[0], "input_quantizer", None)
        if query_quantizer is None:
            continue
        query_state = query_quantizer.state_dict()
        for projection in projections[1:]:
            quantizer = getattr(projection, "input_quantizer", None)
            if quantizer is None:
                raise RuntimeError("Shared QKV projection is missing an input quantizer.")
            quantizer.load_state_dict(query_state, strict=True)


def _validate_loaded_checkpoint_layout(
    *,
    model: torch.nn.Module,
    source: MpqCheckpointSource,
) -> None:
    """Detect silent state loss hidden by the compatibility loader's strict=False."""
    ignored_prefixes = ("teacher_model.", "full_model.")
    supplied = {
        key
        for key in source.state_dict
        if not key.startswith(ignored_prefixes)
    }
    expected = set(model.state_dict())
    missing = sorted(expected - supplied)
    unexpected = sorted(supplied - expected)
    if not missing and not unexpected:
        logger.info(
            "Validated exact checkpoint state layout: {} tensors.",
            len(expected),
        )
        return

    message = (
        f"Checkpoint state layout mismatch for {source.path}: "
        f"missing={missing[:20]}, unexpected={unexpected[:20]}"
    )
    if source.purpose == "trainer_resume":
        raise RuntimeError(message)
    logger.warning(message)


def _maybe_apply_erq_reparameterization_for_layer_bank(
    *,
    model,
    base_fp_model,
    quantization_manager,
    current_stage_quant_args,
    training_args,
) -> None:
    run_approach = str(getattr(current_stage_quant_args, "quantization_approach", "")).lower()
    if run_approach != "erq" or not bool(getattr(current_stage_quant_args, "reparam", True)):
        return

    logger.info("Applying ERQ LayerNorm scale reparameterization before LayerBank load.")
    set_quant_state(model, input_quant=True, weight_quant=False)
    with model.early_exit_disabled():
        micro_bs = int(os.getenv("MAQEE_REPARAM_CALIB_BS", "128"))
        if micro_bs <= 0:
            raise ValueError("MAQEE_REPARAM_CALIB_BS must be a positive int")

        calib_x_cpu = getattr(quantization_manager, "calib_data")
        calib_y_cpu = getattr(quantization_manager, "calib_target", None)
        calib_x = calib_x_cpu[:micro_bs].to(training_args.device, non_blocking=True)
        calib_y = None
        if calib_y_cpu is not None:
            calib_y = calib_y_cpu[:micro_bs].to(training_args.device, non_blocking=True)

        with torch.no_grad(), _autocast_context(training_args):
            _ = model.forward_for_calibration(calib_x, calib_y)

    layernorm_scale_reparameterization_hf(
        model,
        base_fp_model.__class__.__name__.lower(),
    )


def _warm_start_unchanged_modules(
    *,
    model,
    warm_start: MpqWarmStart,
    next_stage_bitwidth: list[int],
    label: str,
) -> set[str] | None:
    if not warm_start.available:
        return None

    state_dict = warm_start.state_dict
    bitwidth = warm_start.bitwidth
    if state_dict is None or bitwidth is None:
        return None

    changed_modules = compute_changed_quant_modules(
        model=model,
        prev_w_bits_distribution=bitwidth,
        next_w_bits_distribution=list(next_stage_bitwidth),
    )
    load_prev_checkpoint_excluding_changed(
        model=model,
        prev_state_dict=state_dict,
        changed_quant_modules=changed_modules,
    )
    logger.info(f"{label}: changed quant modules={len(changed_modules)}")
    return changed_modules


def _assert_layer_bank_model_healthy(*, model, quantization_manager) -> None:
    with model.early_exit_disabled():
        calib_acc = quantization_manager.compute_accuracy(model)
    logger.info(f"LayerBank-assembled model calib_acc(one batch)={calib_acc:.4f}")
    if not (calib_acc >= 0.10):
        raise RuntimeError(
            "LayerBank-assembled model calibration accuracy is unexpectedly low. "
            "This usually indicates a mismatch between LayerBank and model skeleton, or missing ERQ reparameterization. "
            "Check: quant.quantization_approach, quant.reparam, model checkpoint, and LayerBank export config."
        )


def _autocast_context(training_args):
    device = getattr(training_args, "device", "")
    is_cuda = device.type == "cuda" if isinstance(device, torch.device) else str(device).startswith("cuda")
    if is_cuda and bool(getattr(training_args, "bf16", False)):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()
