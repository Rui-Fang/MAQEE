"""Trainer callbacks for highway freezing, logging, and statistics."""

import json
import os
import re
import math
from typing import Dict, Optional

import torch
from loguru import logger
from quantization.common.fast_infer import (
    refresh_trainable_weight_caches,
    sync_fast_infer_to_frozen_state,
    sync_trainable_weight_caches,
)
from transformers import TrainerCallback, TrainerControl, TrainerState
from transformers.training_args import TrainingArguments


class BackboneFreezingCallback(TrainerCallback):
    """
    Callback to handle backbone freezing and unfreezing.

    This callback manages the frozen state of the backbone parameters.
    It supports:
    1. Initial freezing with optional LayerNorm keeping.
    2. Scheduled unfreezing after a fixed number of epochs.
    """

    def __init__(
        self,
        unfreeze_epoch: Optional[int] = None,
        unfreeze_step: Optional[int] = None,
        freeze_at_start: bool = True,
        keep_layernorm: bool = False,
        unfreeze_pattern: str = r"highway",
        output_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.unfreeze_epoch = unfreeze_epoch
        self.unfreeze_step = unfreeze_step
        self.freeze_at_start = freeze_at_start
        self.keep_layernorm = keep_layernorm
        self.unfreeze_regex = re.compile(unfreeze_pattern)
        self.output_dir = output_dir
        self._unfrozen = False
        self._status_saved = False

    @staticmethod
    def _sync_frozen_weight_cache(args, model) -> None:
        """Cache only frozen quantized weights and invalidate trainable ones."""
        if model is None:
            return
        device_value = getattr(args, "device", None)
        device = torch.device(device_value) if device_value is not None else None
        enabled, reset = sync_fast_infer_to_frozen_state(
            model,
            device,
            require_weight_quant_enabled=True,
        )
        if enabled or reset:
            logger.info(
                "Frozen-weight cache synchronized: {} modules cached, {} trainable modules reset.",
                enabled,
                reset,
            )

    @staticmethod
    def _configure_frozen_training_depth(model, freeze: bool) -> None:
        """Stop frozen encoders after their final trainable highway exit."""
        if model is None:
            return
        model._skip_frozen_backbone_loss = bool(freeze)
        config = getattr(model, "config", None)
        if config is not None and hasattr(config, "highway_loss_coeff"):
            if not hasattr(model, "_unfrozen_highway_loss_coeff"):
                model._unfrozen_highway_loss_coeff = float(config.highway_loss_coeff)
            unfrozen_coeff = float(model._unfrozen_highway_loss_coeff)
            frozen_coeff = getattr(config, "frozen_highway_loss_coeff", None)
            selected_coeff = (
                float(frozen_coeff)
                if freeze and frozen_coeff is not None
                else unfrozen_coeff
            )
            config.highway_loss_coeff = selected_coeff
            logger.info(
                "Highway loss coefficient set to {:.4f} for {} backbone.",
                selected_coeff,
                "frozen" if freeze else "unfrozen",
            )
        configured = 0
        for module in model.modules():
            position_exits = getattr(module, "position_exits", None)
            if not position_exits or not hasattr(module, "layer"):
                continue
            module.training_max_layer = max(int(layer) for layer in position_exits) if freeze else None
            configured += 1
        if configured:
            logger.info(
                "Frozen training depth {} for {} encoder(s).",
                "truncated at final highway exit" if freeze else "restored to full depth",
                configured,
            )

    def on_train_begin(self, args, state, control, **kwargs):
        """Ensure backbone is frozen at start if we haven't reached unfreeze_epoch."""

        if self.freeze_at_start:
            if self.unfreeze_epoch is not None and self.unfreeze_epoch == 0:
                self.freeze_backbone(kwargs.get("model"), freeze=False)
                self._unfrozen = True
            else:
                self.freeze_backbone(kwargs.get("model"), freeze=True)
                self._unfrozen = False
            self._configure_frozen_training_depth(kwargs.get("model"), freeze=not self._unfrozen)
            self._sync_frozen_weight_cache(args, kwargs.get("model"))

    def on_epoch_begin(self, args, state, control, **kwargs):
        if self.unfreeze_step is not None:
            return
        if self.unfreeze_epoch is None:
            return

        epoch = state.epoch
        if epoch is None:
            logger.warning("Epoch is None. Skipping freezing backbone.")
            return

        current_epoch_int = int(epoch)

        if not self._unfrozen and current_epoch_int >= self.unfreeze_epoch:
            logger.info(f"Epoch {current_epoch_int} begin: Unfreezing backbone trunk parameters PERMANENTLY.")
            self.freeze_backbone(kwargs.get("model"), freeze=False)
            self._configure_frozen_training_depth(kwargs.get("model"), freeze=False)
            self._sync_frozen_weight_cache(args, kwargs.get("model"))
            self._unfrozen = True
        elif not self._unfrozen:
            logger.info(
                f"Epoch {current_epoch_int} begin: Backbone remains frozen (waiting for epoch {self.unfreeze_epoch})."
            )

    def on_step_begin(self, args, state, control, **kwargs):
        if self.unfreeze_step is None or self._unfrozen:
            return
        current_step = int(getattr(state, "global_step", 0) or 0)
        if current_step < int(self.unfreeze_step):
            return
        logger.info("Step {} begin: Unfreezing backbone trunk parameters PERMANENTLY.", current_step)
        self.freeze_backbone(kwargs.get("model"), freeze=False)
        self._configure_frozen_training_depth(kwargs.get("model"), freeze=False)
        self._sync_frozen_weight_cache(args, kwargs.get("model"))
        self._unfrozen = True

    def freeze_backbone(self, model, freeze: bool = True):
        """
        Freeze or unfreeze backbone parameters.

        Args:
            model: The model to modify
            freeze: If True, freeze backbone (set requires_grad=False).
                    If False, unfreeze (set requires_grad=True).
        """
        if model is None:
            raise ValueError("Model is None; cannot freeze backbone.")

        frozen_params = []
        trainable_params = []

        for name, param in model.named_parameters():
            if self.unfreeze_regex.search(name):
                param.requires_grad = True
                trainable_params.append(name)
            else:
                if freeze:
                    param.requires_grad = False
                    frozen_params.append(name)
                else:
                    param.requires_grad = True
                    trainable_params.append(name)

        if freeze and self.keep_layernorm:
            ln_trainable = 0
            for m in model.modules():
                if isinstance(m, torch.nn.LayerNorm):
                    for p in m.parameters(recurse=False):
                        if not p.requires_grad:
                            p.requires_grad = True
                            ln_trainable += 1
            if ln_trainable > 0:
                logger.info(f"Backbone frozen with LayerNorm enabled: {ln_trainable} LN params unfrozen.")

        state_str = "FROZEN" if freeze else "UNFROZEN"
        logger.info(
            f"Backbone {state_str}: {len(frozen_params)} params frozen, {len(trainable_params)} params trainable."
        )

        if freeze and not self._status_saved:
            self._save_freeze_status(frozen_params, trainable_params)
            self._status_saved = True

    def _save_freeze_status(self, frozen_params: list, trainable_params: list):
        """Save freeze status to output_dir/freeze_status.txt."""
        if not self.output_dir:
            return

        status_path = os.path.join(self.output_dir, "freeze_status.txt")
        with open(status_path, "w") as f:
            f.write("Backbone Freeze Status\n")
            f.write("=" * 60 + "\n")
            f.write(f"Unfreeze pattern: {self.unfreeze_regex.pattern}\n")
            f.write(f"Keep LayerNorm: {self.keep_layernorm}\n")
            f.write(f"Unfreeze epoch: {self.unfreeze_epoch}\n\n")

            f.write(f"TRAINABLE PARAMETERS ({len(trainable_params)}):\n")
            f.write("-" * 60 + "\n")
            for name in trainable_params:
                f.write(f"  {name}\n")

            f.write(f"\nFROZEN PARAMETERS ({len(frozen_params)}):\n")
            f.write("-" * 60 + "\n")
            for name in frozen_params:
                f.write(f"  {name}\n")

        logger.info(f"Freeze status saved to {status_path}")


class LocalCompileCallback(TrainerCallback):
    """Compile stable submodules while leaving dynamic early-exit control in Python."""

    def __init__(
        self,
        mode: str = "default",
        cudagraphs: bool = False,
        compile_teacher: bool = True,
        scope: str = "blocks",
    ) -> None:
        if scope not in {"blocks", "encoder"}:
            raise ValueError("local_torch_compile_scope must be 'blocks' or 'encoder'")
        self.mode = mode
        self.cudagraphs = cudagraphs
        self.compile_teacher = compile_teacher
        self.scope = scope
        self._compiled_model_ids: set[int] = set()

    def _compile_forward(self, module: torch.nn.Module, *, compile_in_eval: bool = False) -> bool:
        if bool(getattr(module, "_maqee_local_compiled", False)):
            return False
        eager_forward = module.forward
        # PyTorch accepts either mode or options for compilation.
        compile_policy = (
            {"mode": self.mode}
            if self.cudagraphs
            else {"options": {"triton.cudagraphs": False}}
        )
        compiled_forward = torch.compile(
            eager_forward,
            backend="inductor",
            fullgraph=False,
            dynamic=False,
            **compile_policy,
        )

        def _dispatch(*args, **kwargs):
            # Use eager evaluation to avoid reusing CUDA Graph buffers across batch shapes.
            if compile_in_eval or module.training:
                return compiled_forward(*args, **kwargs)
            return eager_forward(*args, **kwargs)

        module.forward = _dispatch
        module._maqee_eager_forward = eager_forward
        module._maqee_compiled_forward = compiled_forward
        module._maqee_local_compiled = True
        return True

    def on_train_begin(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None or id(model) in self._compiled_model_ids:
            return
        if not torch.cuda.is_available():
            logger.warning("Skipping local torch.compile because CUDA is unavailable.")
            return

        torch.set_float32_matmul_precision("high")

        main_model = getattr(model, "main_model", None)
        encoder = getattr(main_model, "encoder", None)
        targets: list[torch.nn.Module] = []
        if self.scope == "encoder":
            if encoder is not None:
                targets.append(encoder)
            else:
                logger.warning("Could not resolve complete encoder for local torch.compile.")
        else:
            try:
                targets.extend(list(model.encoder_layers))
            except (AttributeError, TypeError):
                logger.warning("Could not resolve encoder layers for local torch.compile.")

            highway = getattr(encoder, "highway", None)
            if highway is not None:
                targets.extend(list(highway))

        compiled = sum(int(self._compile_forward(module)) for module in targets)
        if self.compile_teacher:
            teacher = getattr(model, "teacher_model", None)
            if teacher is not None:
                compiled += int(self._compile_forward(teacher, compile_in_eval=True))

        self._compiled_model_ids.add(id(model))
        logger.info(
            "Local torch.compile prepared {} modules "
            "(mode={}, cudagraphs={}, scope={}, teacher={}, fp32_matmul_precision={}).",
            compiled,
            self.mode,
            self.cudagraphs,
            self.scope,
            self.compile_teacher,
            torch.get_float32_matmul_precision(),
        )


class RuntimeIntervalCallback(TrainerCallback):
    """Reapply runtime logging/eval/save intervals after checkpoint restore."""

    def on_train_begin(self, args, state, control, **kwargs):
        for name in ("logging_steps", "eval_steps", "save_steps"):
            configured = getattr(args, name, None)
            if configured is None:
                continue
            value = int(configured)
            if value > 0:
                setattr(state, name, value)
        logger.info(
            "Runtime intervals synchronized: logging_steps={}, eval_steps={}, save_steps={}.",
            state.logging_steps,
            state.eval_steps,
            state.save_steps,
        )


class SampleAwareCosineCallback(TrainerCallback):
    """Map LR progress to processed samples after an effective-batch change."""

    def __init__(
        self,
        *,
        reference_max_steps: int,
        switch_step: int,
        step_scale: float,
        batch_scale: float = 1.0,
    ) -> None:
        if reference_max_steps <= 0:
            raise ValueError("sample_lr_reference_max_steps must be positive")
        if switch_step < 0:
            raise ValueError("sample_lr_switch_step must be non-negative")
        if step_scale <= 0 or batch_scale <= 0:
            raise ValueError("sample LR scales must be positive")
        self.reference_max_steps = int(reference_max_steps)
        self.switch_step = int(switch_step)
        self.step_scale = float(step_scale)
        self.batch_scale = float(batch_scale)
        self.base_lrs: list[float] | None = None

    def _logical_step(self, actual_step: int) -> float:
        if actual_step <= self.switch_step:
            return float(actual_step)
        return self.switch_step + (actual_step - self.switch_step) * self.step_scale

    def _factor(self, args, logical_step: float) -> float:
        warmup_steps = int(getattr(args, "warmup_steps", 0) or 0)
        if warmup_steps <= 0:
            warmup_steps = int(round(float(getattr(args, "warmup_ratio", 0.0)) * self.reference_max_steps))
        if logical_step < warmup_steps:
            return logical_step / max(1.0, float(warmup_steps))
        progress = (logical_step - warmup_steps) / max(
            1.0,
            float(self.reference_max_steps - warmup_steps),
        )
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def _apply(self, args, state, optimizer, lr_scheduler) -> None:
        if optimizer is None:
            return
        if self.base_lrs is None:
            scheduler_bases = getattr(lr_scheduler, "base_lrs", None)
            if scheduler_bases and len(scheduler_bases) == len(optimizer.param_groups):
                self.base_lrs = [float(value) for value in scheduler_bases]
            else:
                self.base_lrs = [
                    float(group.get("initial_lr", group["lr"]))
                    for group in optimizer.param_groups
                ]
        logical_step = self._logical_step(int(getattr(state, "global_step", 0) or 0))
        factor = self._factor(args, logical_step)
        lrs = [
            base_lr * self.batch_scale * factor
            for base_lr in self.base_lrs
        ]
        for group, lr in zip(optimizer.param_groups, lrs):
            group["lr"] = lr
        if lr_scheduler is not None and hasattr(lr_scheduler, "_last_lr"):
            lr_scheduler._last_lr = list(lrs)
        model = getattr(self, "_model", None)
        if model is not None:
            model._sample_lr_logical_step = logical_step

    def on_train_begin(self, args, state, control, **kwargs):
        self._model = kwargs.get("model")
        self._apply(args, state, kwargs.get("optimizer"), kwargs.get("lr_scheduler"))
        logger.info(
            "Sample-aware LR enabled: reference_steps={}, switch_step={}, step_scale={}, batch_scale={}.",
            self.reference_max_steps,
            self.switch_step,
            self.step_scale,
            self.batch_scale,
        )

    def on_step_end(self, args, state, control, **kwargs):
        self._apply(args, state, kwargs.get("optimizer"), kwargs.get("lr_scheduler"))


class TrainableWeightCacheCallback(TrainerCallback):
    """Refresh trainable ERQ weight values once per optimizer update."""

    def __init__(self) -> None:
        self._logged_initial = False

    def _sync(self, model) -> None:
        if model is None:
            return
        enabled, reset = sync_trainable_weight_caches(model)
        if (enabled or reset) and not self._logged_initial:
            logger.info(
                "Trainable STE weight cache synchronized: {} enabled, {} reset.",
                enabled,
                reset,
            )
            self._logged_initial = True

    def on_train_begin(self, args, state, control, **kwargs):
        self._sync(kwargs.get("model"))

    def on_step_begin(self, args, state, control, **kwargs):
        # Refresh caches when scheduled unfreezing changes trainable modules.
        self._sync(kwargs.get("model"))

    def on_optimizer_step(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is not None:
            refresh_trainable_weight_caches(model)


class TeacherDistillationScheduleCallback(TrainerCallback):
    """Run the frozen teacher every N optimizer steps."""

    def __init__(self, interval: int = 1) -> None:
        if int(interval) < 1:
            raise ValueError("teacher_distill_interval must be >= 1")
        self.interval = int(interval)

    def _configure(self, model, step: int) -> None:
        if model is None:
            return
        enabled = step % self.interval == 0
        model._teacher_distill_enabled = enabled
        model._teacher_distill_scale = float(self.interval if enabled else 0.0)

    def on_train_begin(self, args, state, control, **kwargs):
        self._configure(kwargs.get("model"), int(getattr(state, "global_step", 0) or 0))
        if self.interval > 1:
            logger.info(
                "Teacher distillation scheduled every {} optimizer steps with expectation-preserving scaling.",
                self.interval,
            )

    def on_step_begin(self, args, state, control, **kwargs):
        self._configure(kwargs.get("model"), int(getattr(state, "global_step", 0) or 0))


class DetailedLossesCallback(TrainerCallback):
    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Optional[Dict[str, float]] = None,
        **kwargs,
    ):
        if not hasattr(state, "loss_dict") or state.loss_dict is None:
            return

        loss_logs = {}
        for key, value in state.loss_dict.items():
            try:
                if isinstance(value, torch.Tensor):
                    loss_logs[f"train/{key}"] = value.float().mean().item()
                elif isinstance(value, (int, float)):
                    loss_logs[f"train/{key}"] = float(value)
                else:
                    loss_logs[f"train/{key}"] = float(value)
            except Exception as e:
                logger.warning(f"Could not log detailed loss for key '{key}' with value {value}: {e}")

        if logs is not None:
            logs.update(loss_logs)

        state.loss_dict = None


class ExitLayerStatsCallback(TrainerCallback):
    """Collect exit layers during prediction."""

    def __init__(self):
        self.exit_layers_buffer = []

    def on_prediction_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """Collect exit layer information during prediction steps."""
        self.exit_layers_buffer.append(kwargs.get("outputs", {}).get("exit_layers", []))

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """Clean up any remaining data after training."""
        self.exit_layers_buffer.clear()


def pretty_size(n):
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.2f}K"
    return str(n)


def model_param_stats(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable

    dtype = next(model.parameters()).dtype
    bytes_per_param = torch.finfo(dtype).bits // 8 if dtype.is_floating_point else torch.iinfo(dtype).bits // 8
    param_bytes = total * bytes_per_param

    return {
        "total_params": total,
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
        "bytes_per_param": bytes_per_param,
        "param_mem_MB": param_bytes / (1024**2),
        "dtype": str(dtype),
    }


class ModelStatsCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        model = kwargs["model"]
        stats = model_param_stats(model)
        msg = (
            "\n===== Model Stats (before training) =====\n"
            f"Total parameters:     {pretty_size(stats['total_params'])} ({stats['total_params']:,})\n"
            f"Trainable parameters: {pretty_size(stats['trainable_params'])} ({stats['trainable_params']:,})\n"
            f"Non-trainable:        {pretty_size(stats['non_trainable_params'])} ({stats['non_trainable_params']:,})\n"
            f"Param dtype:          {stats['dtype']}  (~{stats['bytes_per_param']} bytes/param)\n"
            f"Param memory (est.):  {stats['param_mem_MB']:.2f} MB\n"
            "=========================================\n"
        )
        logger.info(msg)


class EarlyStoppingCallback(TrainerCallback):
    """Stop on post-hoc validation efficiency instead of noisy train loss.

    A uniform confidence-threshold sweep is evaluated after each validation.
    Once any threshold reaches ``target_acc``, lower average exit layer is
    better. Until then, higher mean accuracy over the complete sweep is better.
    """

    def __init__(
        self,
        *,
        target_acc: float,
        patience: int = 3,
        threshold_min: float = 0.6,
        threshold_max: float = 1.0,
        threshold_steps: int = 21,
        exit_min_delta: float = 0.01,
        accuracy_min_delta: float = 1e-4,
    ) -> None:
        super().__init__()
        if patience <= 0:
            raise ValueError("early-stopping patience must be positive")
        if threshold_steps < 2:
            raise ValueError("early-stopping threshold_steps must be at least 2")
        if not 0.0 <= threshold_min <= threshold_max <= 1.0:
            raise ValueError("early-stopping thresholds must satisfy 0 <= min <= max <= 1")
        self.target_acc = float(target_acc)
        self.patience = int(patience)
        self.threshold_min = float(threshold_min)
        self.threshold_max = float(threshold_max)
        self.threshold_steps = int(threshold_steps)
        self.exit_min_delta = float(exit_min_delta)
        self.accuracy_min_delta = float(accuracy_min_delta)
        self.best_mode: Optional[str] = None
        self.best_value: Optional[float] = None
        self.best_selected_accuracy: Optional[float] = None
        self.evals_without_improvement = 0
        self._state_loaded = False

    @staticmethod
    def _state_path(args: TrainingArguments) -> str:
        return os.path.join(str(args.output_dir), "posthoc_early_stopping_state.json")

    def on_train_begin(self, args, state, control, **kwargs):
        if self._state_loaded:
            return
        self._state_loaded = True
        path = self._state_path(args)
        if not os.path.isfile(path):
            return
        try:
            with open(path) as f:
                saved = json.load(f)
            self.best_mode = saved.get("best_mode")
            value = saved.get("best_value")
            self.best_value = None if value is None else float(value)
            selected_accuracy = saved.get("best_selected_accuracy")
            self.best_selected_accuracy = None if selected_accuracy is None else float(selected_accuracy)
            self.evals_without_improvement = int(saved.get("evals_without_improvement", 0))
            logger.info(
                "Restored post-hoc early-stopping state: mode={} best={} bad_evals={}.",
                self.best_mode,
                self.best_value,
                self.evals_without_improvement,
            )
            if self.evals_without_improvement >= self.patience:
                logger.warning(
                    "Restored terminal early-stopping state at global_step={}; "
                    "skipping repeated fine-tuning and continuing post-processing.",
                    int(saved.get("global_step", state.global_step)),
                )
                control.should_training_stop = True
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("Could not restore post-hoc early-stopping state from {}: {}", path, exc)

    def _save_state(self, args: TrainingArguments, state: TrainerState) -> None:
        path = self._state_path(args)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(
                {
                    "global_step": int(state.global_step),
                    "best_mode": self.best_mode,
                    "best_value": self.best_value,
                    "best_selected_accuracy": self.best_selected_accuracy,
                    "evals_without_improvement": self.evals_without_improvement,
                },
                f,
                indent=2,
            )
        os.replace(tmp_path, path)

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: Optional[Dict[str, float]] = None,
        **kwargs,
    ):
        if metrics is None or "eval_early_stop_feasible" not in metrics:
            logger.warning("Skipping post-hoc early stopping: compact sweep metrics unavailable.")
            return

        feasible = float(metrics["eval_early_stop_feasible"]) >= 0.5
        mode = "target_exit_layer" if feasible else "mean_accuracy"
        value = float(
            metrics["eval_early_stop_target_exit_layer"]
            if feasible
            else metrics["eval_early_stop_sweep_mean_accuracy"]
        )
        selected_threshold = float(metrics["eval_early_stop_selected_threshold"])
        selected_accuracy = float(metrics["eval_early_stop_selected_accuracy"])
        mean_accuracy = float(metrics["eval_early_stop_sweep_mean_accuracy"])

        if mode == "target_exit_layer" and self.best_mode != mode:
            # Reaching the accuracy constraint dominates every fallback score.
            improved = True
        elif self.best_mode is not None and self.best_mode != mode:
            # Once feasibility has been reached, losing it is not improvement.
            improved = False
        elif self.best_value is None:
            improved = True
        elif mode == "target_exit_layer":
            exit_improved = value < self.best_value - self.exit_min_delta
            same_exit = abs(value - self.best_value) <= self.exit_min_delta
            accuracy_improved = (
                self.best_selected_accuracy is None
                or selected_accuracy > self.best_selected_accuracy + self.accuracy_min_delta
            )
            # At equal depth, accuracy can still improve before any early exit is useful.
            improved = exit_improved or (same_exit and accuracy_improved)
        else:
            improved = value > self.best_value + self.accuracy_min_delta

        if improved:
            self.best_mode = mode
            self.best_value = value
            self.best_selected_accuracy = selected_accuracy
            self.evals_without_improvement = 0
        else:
            self.evals_without_improvement += 1

        logger.info(
            "Post-hoc early stopping: mode={} value={:.6f} threshold={:.3f} "
            "selected_acc={:.4f} mean_acc={:.4f} best={} bad_evals={}/{}.",
            mode,
            value,
            selected_threshold,
            selected_accuracy,
            mean_accuracy,
            self.best_value,
            self.evals_without_improvement,
            self.patience,
        )
        if bool(getattr(state, "is_world_process_zero", True)):
            self._save_state(args, state)

        if self.evals_without_improvement >= self.patience:
            logger.warning(
                "EarlyStopping triggered: post-hoc {} did not improve for {} validations "
                "(best={}, current={:.6f}).",
                self.best_mode,
                self.patience,
                self.best_value,
                value,
            )
            control.should_training_stop = True


__all__ = [
    "DetailedLossesCallback",
    "EarlyStoppingCallback",
    "ExitLayerStatsCallback",
    "ModelStatsCallback",
    "RuntimeIntervalCallback",
]
