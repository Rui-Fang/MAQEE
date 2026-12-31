from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from trainer import HighwayTrainer

from .controller import McQueenController


def merge_masked_gradients(
    final_gradient: torch.Tensor | None,
    exit_gradient: torch.Tensor | None,
    regularizer_gradient: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Apply McQueen's element-wise sign-agreement mask."""
    result = final_gradient
    if final_gradient is not None and exit_gradient is not None:
        mask = torch.sign(final_gradient) == torch.sign(exit_gradient)
        result = final_gradient + exit_gradient * mask.to(exit_gradient.dtype)
    elif exit_gradient is not None:
        result = exit_gradient
    if regularizer_gradient is not None:
        result = regularizer_gradient if result is None else result + regularizer_gradient
    return result


class McQueenTrainer(HighwayTrainer):
    """HighwayTrainer with McQueen BOP loss and gradient masking."""

    def __init__(self, *args, **kwargs):
        self.mcqueen_controller: McQueenController = kwargs.pop("mcqueen_controller")
        self.mcqueen_target_bits = float(kwargs.pop("mcqueen_target_bits", 4.0))
        self.mcqueen_budget_start_bits = float(kwargs.pop("mcqueen_budget_start_bits", 8.0))
        self.mcqueen_budget_warmup_ratio = float(kwargs.pop("mcqueen_budget_warmup_ratio", 0.05))
        self.mcqueen_budget_tighten_ratio = float(kwargs.pop("mcqueen_budget_tighten_ratio", 0.75))
        self.mcqueen_bops_gamma = float(kwargs.pop("mcqueen_bops_gamma", 0.1))
        self.mcqueen_bops_gamma_lr = float(kwargs.pop("mcqueen_bops_gamma_lr", 1.0e-2))
        self.mcqueen_bops_gamma_max = float(kwargs.pop("mcqueen_bops_gamma_max", 20.0))
        self.mcqueen_bops_rho = float(kwargs.pop("mcqueen_bops_rho", 0.25))
        self.mcqueen_precision_lr = float(kwargs.pop("mcqueen_precision_lr", 3.0e-3))
        self.mcqueen_constant_precision_lr = bool(kwargs.pop("mcqueen_constant_precision_lr", True))
        self.mcqueen_exit_loss_coeff = float(kwargs.pop("mcqueen_exit_loss_coeff", 1.0))
        self.mcqueen_gradient_masking = bool(kwargs.pop("mcqueen_gradient_masking", True))
        self.mcqueen_gradient_mask_interval = int(kwargs.pop("mcqueen_gradient_mask_interval", 1))
        self._mcqueen_gamma_updated_step = -1
        self._mcqueen_precision_group_index: int | None = None
        self._latest_mcqueen_metrics: dict[str, torch.Tensor | float] = {}
        super().__init__(*args, **kwargs)

    @staticmethod
    def scheduled_target_bits(
        step: int,
        max_steps: int,
        *,
        start_bits: float,
        target_bits: float,
        warmup_ratio: float,
        tighten_ratio: float,
    ) -> float:
        progress = min(max(float(step) / max(int(max_steps), 1), 0.0), 1.0)
        if progress <= warmup_ratio:
            return float(start_bits)
        fraction = min((progress - warmup_ratio) / max(tighten_ratio, 1.0e-12), 1.0)
        return float(start_bits + (target_bits - start_bits) * fraction)

    def create_optimizer(self):
        precision_parameters = self.mcqueen_controller.precision_parameters()
        original_flags = [parameter.requires_grad for parameter in precision_parameters]
        for parameter in precision_parameters:
            parameter.requires_grad_(False)
        try:
            optimizer = super().create_optimizer()
        finally:
            for parameter, requires_grad in zip(precision_parameters, original_flags):
                parameter.requires_grad_(requires_grad)
        if precision_parameters:
            optimizer.add_param_group(
                {
                    "params": precision_parameters,
                    "lr": self.mcqueen_precision_lr,
                    "weight_decay": 0.0,
                }
            )
            self._mcqueen_precision_group_index = len(optimizer.param_groups) - 1
        return optimizer

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        scheduler = super().create_scheduler(num_training_steps, optimizer=optimizer)
        index = self._mcqueen_precision_group_index
        if (
            self.mcqueen_constant_precision_lr
            and index is not None
            and hasattr(scheduler, "lr_lambdas")
            and index < len(scheduler.lr_lambdas)
        ):
            scheduler.lr_lambdas[index] = lambda _step: 1.0
            scheduler.base_lrs[index] = self.mcqueen_precision_lr
            scheduler.optimizer.param_groups[index]["lr"] = self.mcqueen_precision_lr
        return scheduler

    @staticmethod
    def next_budget_multiplier(
        current: float,
        relative_error: float,
        *,
        dual_lr: float,
        maximum: float,
    ) -> float:
        return min(max(float(current) + float(dual_lr) * float(relative_error), 0.0), float(maximum))

    @staticmethod
    def budget_regularizer(relative_error: torch.Tensor, *, gamma: float, rho: float) -> torch.Tensor:
        """Symmetric adaptive target penalty whose gradient reverses across the budget."""
        return float(gamma) * relative_error.abs() + 0.5 * float(rho) * relative_error.square()

    def _update_budget_multiplier(self, relative_error: torch.Tensor) -> None:
        step = int(self.state.global_step)
        if step == self._mcqueen_gamma_updated_step:
            return
        self.mcqueen_bops_gamma = self.next_budget_multiplier(
            self.mcqueen_bops_gamma,
            float(relative_error.detach()),
            dual_lr=self.mcqueen_bops_gamma_lr,
            maximum=self.mcqueen_bops_gamma_max,
        )
        self._mcqueen_gamma_updated_step = step

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        logs = dict(logs)
        for key, value in self._latest_mcqueen_metrics.items():
            if torch.is_tensor(value):
                value = float(value.detach())
            logs.setdefault(key, float(value))
        super().log(logs, start_time=start_time)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        **kwargs,
    ):
        if not model.training:
            outputs = model(**inputs)
            loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

        self.mcqueen_controller.clamp_precisions_()
        labels = inputs.get("labels")
        if labels is None:
            raise ValueError("McQueen training requires labels")
        forward_inputs = {key: value for key, value in inputs.items() if key != "labels"}
        outputs = model(**forward_inputs, return_exit_outputs=True)
        metric_logits = outputs.logits
        final_logits = metric_logits[0] if isinstance(metric_logits, (tuple, list)) else metric_logits
        exit_outputs = outputs.exit_outputs
        if exit_outputs is None or not exit_outputs.all_highway_logits:
            raise RuntimeError("McQueen training requires highway exit logits")

        final_loss = F.cross_entropy(final_logits.float(), labels.long())
        # Summing exit losses preserves their scale relative to the BOP penalty.
        exit_loss = (
            torch.stack(
                [F.cross_entropy(logits.float(), labels.long()) for logits in exit_outputs.all_highway_logits]
            ).sum()
            * self.mcqueen_exit_loss_coeff
        )
        budget_bits = self.scheduled_target_bits(
            self.state.global_step,
            self.state.max_steps,
            start_bits=self.mcqueen_budget_start_bits,
            target_bits=self.mcqueen_target_bits,
            warmup_ratio=self.mcqueen_budget_warmup_ratio,
            tighten_ratio=self.mcqueen_budget_tighten_ratio,
        )
        relative_bops_error = self.mcqueen_controller.relative_bops_error(budget_bits)
        self._update_budget_multiplier(relative_bops_error)
        bops_loss = relative_bops_error.abs()
        augmented_penalty = 0.5 * self.mcqueen_bops_rho * relative_bops_error.square()
        regularizer = self.budget_regularizer(
            relative_bops_error,
            gamma=self.mcqueen_bops_gamma,
            rho=self.mcqueen_bops_rho,
        )
        actual_loss = final_loss + exit_loss + regularizer

        mask_active = (
            self.mcqueen_gradient_masking and self.state.global_step % self.mcqueen_gradient_mask_interval == 0
        )
        if mask_active:
            loss = self._masked_surrogate_loss(
                model=model,
                final_loss=final_loss,
                exit_loss=exit_loss,
                regularizer=regularizer,
                reported_loss=actual_loss,
            )
        else:
            loss = actual_loss

        self.state.loss_dict = {
            "mcqueen_final_ce": final_loss.detach(),
            "mcqueen_exit_ce": exit_loss.detach(),
            "mcqueen_bops_loss": bops_loss.detach(),
            "mcqueen_relative_bops_error": relative_bops_error.detach(),
            "mcqueen_augmented_penalty": augmented_penalty.detach(),
            "mcqueen_bops_gamma": self.mcqueen_bops_gamma,
            "mcqueen_normalized_bops": self.mcqueen_controller.normalized_bops().detach(),
            "mcqueen_equivalent_bits": self.mcqueen_controller.equivalent_bits().detach(),
            "mcqueen_mean_precision": self.mcqueen_controller.mean_precision().detach(),
            "mcqueen_budget_bits": budget_bits,
            "mcqueen_mask_active": float(mask_active),
        }
        self._latest_mcqueen_metrics = dict(self.state.loss_dict)
        return (loss, outputs) if return_outputs else loss

    @staticmethod
    def _masked_surrogate_loss(
        *,
        model: nn.Module,
        final_loss: torch.Tensor,
        exit_loss: torch.Tensor,
        regularizer: torch.Tensor,
        reported_loss: torch.Tensor,
    ) -> torch.Tensor:
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        final_grads = torch.autograd.grad(final_loss, parameters, retain_graph=True, allow_unused=True)
        exit_grads = torch.autograd.grad(exit_loss, parameters, retain_graph=True, allow_unused=True)
        if regularizer.requires_grad:
            regularizer_grads = torch.autograd.grad(regularizer, parameters, retain_graph=True, allow_unused=True)
        else:
            regularizer_grads = (None,) * len(parameters)

        surrogate = reported_loss.new_zeros(())
        for parameter, final_grad, exit_grad, regularizer_grad in zip(
            parameters, final_grads, exit_grads, regularizer_grads
        ):
            merged = merge_masked_gradients(final_grad, exit_grad, regularizer_grad)
            if merged is not None:
                surrogate = surrogate + (parameter * merged.detach()).sum()
        return reported_loss.detach() + surrogate - surrogate.detach()
