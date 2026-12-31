from __future__ import annotations

import gc
import os
from pathlib import Path

import torch
from loguru import logger
from transformers import TrainerCallback

from quantization.layer_bank import collect_quant_module_names, get_module_layer_id


def jsonable_metrics(metrics: dict) -> dict:
    out: dict = {}
    for k, v in (metrics or {}).items():
        if isinstance(v, (int, float, str, bool)):
            out[str(k)] = v
            continue
        try:
            out[str(k)] = float(v)
        except Exception:
            continue
    return out


def _get_first_float(metrics: dict, keys: list[str]) -> float | None:
    if not isinstance(metrics, dict):
        return None
    for k in keys:
        if k in metrics:
            try:
                return float(metrics[k])
            except Exception:
                continue
    return None


def extract_eval_accuracy(metrics: dict) -> float | None:
    candidates = [
        "eval_accuracy",
        "eval_acc",
        "eval_top1",
        "accuracy",
        "acc",
    ]
    return _get_first_float(metrics, candidates)


def extract_eval_bops(metrics: dict) -> float | None:
    candidates = [
        "eval_avg_bops_per_sample",
        "avg_bops_per_sample",
        "eval_total_bops",
        "total_bops",
    ]
    return _get_first_float(metrics, candidates)


def run_train_with_optional_profiler(
    exp_helper,
    trainer,
    *,
    output_dir: str,
    last_checkpoint_detected=None,
):
    """Optionally profile exp_helper.run_train via torch.profiler."""
    if os.getenv("MAQEE_PROFILE_RUN_TRAIN", "0") != "1":
        return exp_helper.run_train(trainer, last_checkpoint_detected=last_checkpoint_detected)

    from torch.profiler import (
        ProfilerActivity,
        profile,
        schedule,
        tensorboard_trace_handler,
    )

    prof_dir = os.path.join(output_dir, "prof_run_train")
    Path(prof_dir).mkdir(parents=True, exist_ok=True)
    logger.info(f"Profiling enabled for run_train; traces will be written to: {prof_dir}")
    logger.info(f"Open in TensorBoard: tensorboard --logdir {prof_dir}")

    wait = int(os.getenv("MAQEE_PROFILE_WAIT", "2"))
    warmup = int(os.getenv("MAQEE_PROFILE_WARMUP", "2"))
    active = int(os.getenv("MAQEE_PROFILE_ACTIVE", "4"))
    repeat = int(os.getenv("MAQEE_PROFILE_REPEAT", "1"))
    record_shapes = os.getenv("MAQEE_PROFILE_RECORD_SHAPES", "0") == "1"
    profile_memory = os.getenv("MAQEE_PROFILE_MEMORY", "0") == "1"

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    class _ProfilerStepCallback(TrainerCallback):
        def __init__(self, prof):
            self._prof = prof

        def on_step_end(self, args, state, control, **kwargs):
            self._prof.step()

    cb = None
    with profile(
        activities=activities,
        schedule=schedule(wait=wait, warmup=warmup, active=active, repeat=repeat),
        on_trace_ready=tensorboard_trace_handler(prof_dir),
        record_shapes=record_shapes,
        profile_memory=profile_memory,
        with_stack=True,
    ) as prof:
        cb = _ProfilerStepCallback(prof)
        trainer.add_callback(cb)
        try:
            return exp_helper.run_train(trainer, last_checkpoint_detected=last_checkpoint_detected)
        finally:
            if cb is not None:
                try:
                    trainer.remove_callback(cb)
                except Exception:
                    trainer.remove_callback(type(cb))


def build_calib_dataset(*, dataset, image_processor, n: int = 4096, seed: int = 42):
    """Build a threshold-calibration subset with deterministic eval transforms."""
    explicit_holdout = dataset.get("threshold_calibration")
    val_split = explicit_holdout if explicit_holdout is not None else dataset.get("validation")
    if val_split is None:
        raise ValueError("Dataset has no threshold_calibration/validation split")
    if explicit_holdout is None:
        logger.warning(
            "No disjoint threshold_calibration split is configured; falling back to validation."
        )

    calib = val_split
    if explicit_holdout is None and hasattr(calib, "shuffle"):
        calib = calib.shuffle(seed=seed)
    if hasattr(calib, "select"):
        calib = calib.select(range(min(int(n), len(calib))))
    elif hasattr(calib, "take"):
        calib = calib.take(int(n))

    from data.transforms import get_transforms, transforms_warpper

    eval_tf = get_transforms(image_processor, is_train=False)
    wrapped = transforms_warpper(eval_tf)
    if hasattr(calib, "set_transform"):
        calib.set_transform(wrapped)
    else:
        calib = calib.map(wrapped, batched=True, batch_size=64)
    return calib


def simulate_curve_in_memory(trainer, *, dataset=None, threshold_candidates=None) -> dict:
    dataset = dataset if dataset is not None else trainer.eval_dataset
    results = trainer.simulate_exit(eval_dataset=dataset, thresholds_list=threshold_candidates)

    if not isinstance(results, dict):
        raise TypeError(f"simulate results must be dict, got {type(results)}")
    for k in ["thresholds", "accuracies", "average_bops", "avg_exit_layers"]:
        if k not in results:
            raise RuntimeError(f"simulate results missing key '{k}'")
    return results


def sanity_test_base_fp_model(*, exp_helper, base_fp_model, dataset, training_args) -> None:
    eval_dataset = dataset.get("validation") if dataset.get("validation") is not None else None
    if eval_dataset is None:
        raise ValueError("Dataset has no 'validation' split; cannot sanity-test base FP model")

    logger.info("=== Sanity Test: Base FP Model (EE enabled) ===")
    fp_model = base_fp_model.to(training_args.device)
    trainer_fp = exp_helper.setup_highwaytrainer(model=fp_model, dataset=dataset)
    trainer_fp.model.eval()

    metrics_ee = trainer_fp.evaluate(eval_dataset=eval_dataset)
    logger.info(f"Base FP eval (EE enabled) metrics: {metrics_ee}")

    curve_ee = simulate_curve_in_memory(trainer_fp, dataset=eval_dataset)
    logger.info(
        "Base FP simulate (EE enabled): "
        f"acc@last={curve_ee['accuracies'][-1] if curve_ee.get('accuracies') else 'n/a'}, "
        f"avg_exit={curve_ee['avg_exit_layers'][-1] if curve_ee.get('avg_exit_layers') else 'n/a'}"
    )

    logger.info("=== Sanity Test: Base FP Model (EE disabled) ===")
    with trainer_fp.model.early_exit_disabled():
        metrics_no_ee = trainer_fp.evaluate(eval_dataset=eval_dataset)
        logger.info(f"Base FP eval (EE disabled) metrics: {metrics_no_ee}")

        curve_no_ee = simulate_curve_in_memory(trainer_fp, dataset=eval_dataset)
        logger.info(
            "Base FP simulate (EE disabled): "
            f"acc@last={curve_no_ee['accuracies'][-1] if curve_no_ee.get('accuracies') else 'n/a'}, "
            f"avg_exit={curve_no_ee['avg_exit_layers'][-1] if curve_no_ee.get('avg_exit_layers') else 'n/a'}"
        )

    del trainer_fp
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def dump_model_architecture(
    *,
    output_dir: str,
    model,
    bitwidth_distribution: list[int],
    thresholds,
    use_layer_bank: bool,
) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = os.path.join(output_dir, "arch_pre_train.txt")
    with open(out_path, "w") as f:
        f.write("=== Model (str(model)) ===\n")
        f.write(str(model))
        f.write("\n\n=== MPQ Debug ===\n")
        f.write(f"use_layer_bank={use_layer_bank}\n")
        f.write(f"bitwidth_distribution={bitwidth_distribution}\n")
        f.write(f"exit_threshold={thresholds}\n")


def assert_quant_is_enabled_when_expected(*, model, use_layer_bank: bool) -> None:
    quant_module_names = collect_quant_module_names(model)

    any_weight_quant_enabled = False
    for _, module in model.named_modules():
        if module.__class__.__name__ in {"QuantLinear", "QuantConv2d"}:
            any_weight_quant_enabled |= bool(getattr(module, "use_weight_quant", False))
    if not any_weight_quant_enabled:
        raise RuntimeError(
            "Quant modules were injected but weight quantization is disabled. "
            "This typically happens when LayerBank assembly path forgot to call "
            "set_quant_state(..., weight_quant=True)."
        )

    if use_layer_bank and not quant_module_names:
        raise RuntimeError("use_layer_bank=True but no quant modules found")


def reset_all_input_quantizers_inited(*, model: torch.nn.Module) -> list[str]:
    reset_modules: list[str] = []
    for name, module in model.named_modules():
        if not hasattr(module, "input_quantizer"):
            continue
        q = getattr(module, "input_quantizer")
        if q is None:
            continue

        touched = False
        if hasattr(q, "inited"):
            inited = getattr(q, "inited")
            if torch.is_tensor(inited):
                inited.fill_(0)
                touched = True
            else:
                setattr(q, "inited", 0)
                touched = True

        if hasattr(q, "_python_inited"):
            setattr(q, "_python_inited", False)
            touched = True

        if touched:
            reset_modules.append(name)

    return reset_modules


def compute_changed_quant_modules(
    *,
    model: torch.nn.Module,
    prev_w_bits_distribution: list[int],
    next_w_bits_distribution: list[int],
) -> set[str]:
    if len(prev_w_bits_distribution) != len(next_w_bits_distribution):
        raise ValueError(
            "prev_w_bits_distribution and next_w_bits_distribution must have the same length "
            f"({len(prev_w_bits_distribution)} vs {len(next_w_bits_distribution)})"
        )

    module_names = collect_quant_module_names(model)
    prev_fallback = max(int(x) for x in prev_w_bits_distribution) if prev_w_bits_distribution else 0
    next_fallback = max(int(x) for x in next_w_bits_distribution) if next_w_bits_distribution else 0

    changed: set[str] = set()
    for module_name in module_names:
        layer_id = get_module_layer_id(module_name, model)
        if layer_id is None:
            prev_bit = prev_fallback
            next_bit = next_fallback
        else:
            prev_bit = int(prev_w_bits_distribution[layer_id])
            next_bit = int(next_w_bits_distribution[layer_id])
        if prev_bit != next_bit:
            changed.add(module_name)
    return changed


def load_prev_checkpoint_excluding_changed(
    *,
    model: torch.nn.Module,
    prev_state_dict: dict[str, torch.Tensor],
    changed_quant_modules: set[str],
) -> None:
    changed_weight_quantizer_prefixes = tuple(
        f"{name}.weight_quantizer."
        for name in sorted(changed_quant_modules)
    )
    if changed_weight_quantizer_prefixes:
        # Only weight calibration depends on the changed bit width.
        filtered = {
            key: value
            for key, value in prev_state_dict.items()
            if not key.startswith(changed_weight_quantizer_prefixes)
        }
        # Include fresh calibration buffers explicitly to prevent a reset on load.
        current_state = model.state_dict()
        filtered.update(
            {
                key: value
                for key, value in current_state.items()
                if key.startswith(changed_weight_quantizer_prefixes)
            }
        )
    else:
        filtered = prev_state_dict

    load_result = model.load_state_dict(filtered, strict=False)
    logger.info(
        f"Warm-start loaded prev state_dict (preserved fresh ERQ weight quantizers for "
        f"{len(changed_quant_modules)} changed quant modules). "
        f"Missing={len(load_result.missing_keys)}, unexpected={len(load_result.unexpected_keys)}"
    )
