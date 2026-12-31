import ast
from abc import ABC, abstractmethod
from collections.abc import Iterable
from contextlib import contextmanager
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn.functional as F  # noqa: N812
from loguru import logger
from torch import nn

from .highway_outputs import ExitOutput


def select_posthoc_exit(
    *,
    highway_logits: tuple[torch.Tensor, ...],
    final_logits: torch.Tensor,
    highway_scores: tuple[torch.Tensor, ...],
    thresholds,
    exit_layers,
    final_layer: int,
    patience: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select each sample's first eligible exit from a full-depth forward.

    ``patience > 1`` implements McQueen's prediction-stability policy: an
    early exit is eligible only after that many consecutive classifiers agree.
    """
    if not highway_logits or len(highway_logits) != len(highway_scores):
        raise ValueError("Post-hoc exit requires matching non-empty highway logits and scores")
    if int(patience) < 1:
        raise ValueError("patience must be >= 1")

    scores = torch.stack(highway_scores, dim=1)
    logits = torch.stack(highway_logits + (final_logits,), dim=1)
    threshold_values = torch.as_tensor(thresholds, device=scores.device, dtype=scores.dtype).flatten()
    if threshold_values.numel() == 1:
        threshold_values = threshold_values.expand(scores.shape[1])
    if threshold_values.numel() != scores.shape[1]:
        raise ValueError(f"Expected {scores.shape[1]} thresholds, got {threshold_values.numel()}")

    eligible = scores >= threshold_values.unsqueeze(0)
    if int(patience) > 1:
        predictions = torch.stack([head.argmax(dim=-1) for head in highway_logits], dim=1)
        streak = torch.ones_like(predictions, dtype=torch.long)
        for index in range(1, predictions.shape[1]):
            agrees = predictions[:, index].eq(predictions[:, index - 1])
            streak[:, index] = torch.where(agrees, streak[:, index - 1] + 1, 1)
        eligible = eligible & streak.ge(int(patience))

    final_exit = torch.ones((scores.shape[0], 1), device=scores.device, dtype=torch.bool)
    exit_index = torch.cat((eligible, final_exit), dim=1).to(torch.int8).argmax(dim=1)
    sample_index = torch.arange(scores.shape[0], device=scores.device)
    selected_logits = logits[sample_index, exit_index]

    layer_values = torch.as_tensor(
        list(exit_layers) + [int(final_layer)],
        device=scores.device,
        dtype=torch.long,
    )
    return selected_logits, layer_values[exit_index]


def vectorized_exit_losses(
    *,
    logits: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    thresholds,
    label_smoothing: float,
    teacher_logits: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Compute all early-exit losses without CUDA-driven Python branches.

    Args:
        logits: Exit logits shaped ``[num_exits, batch, classes]``.
        scores: Confidence scores shaped ``[num_exits, batch]``.

    Returns:
        Per-exit CE, optional per-exit KL, and the active-sample mask.
    """

    if logits.ndim != 3:
        raise ValueError(f"Expected exit logits [H, B, C], got {tuple(logits.shape)}")
    if scores.shape != logits.shape[:2]:
        raise ValueError(
            f"Expected exit scores shape {tuple(logits.shape[:2])}, got {tuple(scores.shape)}"
        )

    num_exits, batch_size, num_classes = logits.shape
    threshold_values = torch.as_tensor(thresholds, device=scores.device, dtype=scores.dtype).flatten()
    if threshold_values.numel() == 1:
        threshold_values = threshold_values.expand(num_exits)
    if threshold_values.numel() != num_exits:
        raise ValueError(f"Expected {num_exits} exit thresholds, got {threshold_values.numel()}")

    exited = (scores >= threshold_values[:, None] * 1.1).to(torch.int32)
    active = torch.cummax(exited, dim=0).values.eq(0)
    active_weights = active.to(dtype=torch.float32)
    active_count = active_weights.sum(dim=1).clamp_min(1.0)

    student = torch.nan_to_num(logits.float(), nan=0.0, posinf=100.0, neginf=-100.0).clamp_(
        min=-100.0,
        max=100.0,
    )
    repeated_labels = labels.view(1, batch_size).expand(num_exits, batch_size).reshape(-1).long()
    ce_per_sample = F.cross_entropy(
        student.reshape(num_exits * batch_size, num_classes),
        repeated_labels,
        label_smoothing=label_smoothing,
        reduction="none",
    ).reshape(num_exits, batch_size)
    ce = (ce_per_sample * active_weights).sum(dim=1) / active_count

    if teacher_logits is None:
        return ce, None, active
    if isinstance(teacher_logits, (tuple, list)):
        if not teacher_logits:
            raise RuntimeError("teacher_logits is an empty tuple/list")
        teacher_logits = teacher_logits[0]
    if not isinstance(teacher_logits, torch.Tensor):
        raise TypeError(f"teacher_logits must be a torch.Tensor, got {type(teacher_logits)}")
    if tuple(teacher_logits.shape) != (batch_size, num_classes):
        raise RuntimeError(
            "Teacher/student logits shape mismatch for vectorized KL distillation: "
            f"student={(batch_size, num_classes)} vs teacher={tuple(teacher_logits.shape)}"
        )

    teacher = torch.nan_to_num(
        teacher_logits.float(),
        nan=0.0,
        posinf=100.0,
        neginf=-100.0,
    ).clamp_(min=-100.0, max=100.0)
    teacher_probs = F.softmax(teacher, dim=-1).unsqueeze(0)
    kl_per_sample = F.kl_div(
        F.log_softmax(student, dim=-1),
        teacher_probs.expand_as(student),
        reduction="none",
    ).sum(dim=-1)
    kl = (kl_per_sample * active_weights).sum(dim=1) / active_count
    return ce, kl, active


class ArchType(Enum):
    DEIT = "deit"
    VIT = "vit"
    SWIN = "swin"


class TaskType(Enum):
    CLASSIFICATION = "classification"


class HighwayModelInterface(ABC):
    @property
    @abstractmethod
    def main_model(self) -> nn.Module:
        ...

    @property
    @abstractmethod
    def position_exits(self) -> Dict[int, int]:
        ...

    @property
    @abstractmethod
    def exit_threshold(self) -> List[float]:
        ...

    @exit_threshold.setter
    @abstractmethod
    def exit_threshold(self, value: Union[float, List[float]]):
        ...

    @property
    @abstractmethod
    def total_layers(self) -> int:
        ...

    @property
    def arch_type(self) -> ArchType:
        name = self.__class__.__name__.lower()
        config_type = getattr(getattr(self, "config", None), "model_type", "").lower()
        combined = f"{name} {config_type}"

        if "swin" in combined:
            return ArchType.SWIN
        if "vit" in combined and "deit" not in combined:
            return ArchType.VIT
        return ArchType.DEIT

    @property
    def task_type(self) -> TaskType:
        return TaskType.CLASSIFICATION

    @property
    def encoder_layers(self) -> nn.ModuleList:
        main = self.main_model
        if self.arch_type == ArchType.SWIN:
            return main.encoder.layers
        return main.encoder.layer

    @property
    def num_encoder_layers(self) -> int:
        return self.total_layers

    @property
    def bops_model_type(self) -> str:
        if self.arch_type in (ArchType.DEIT, ArchType.VIT):
            return "deit"
        return "swin"

    @property
    def encoder_config(self):
        main = self.main_model
        if hasattr(main, "encoder") and hasattr(main.encoder, "config"):
            return main.encoder.config
        if hasattr(self, "config"):
            return self.config
        raise AttributeError(
            f"Cannot find encoder_config on {type(self).__name__}. "
            "Model must have main_model.encoder.config or self.config."
        )

    @property
    def highway_type(self) -> str:
        config = getattr(self, "config", None)
        if config is None:
            raise AttributeError(f"Cannot find config on {type(self).__name__}.")
        if not hasattr(config, "highway_type"):
            raise AttributeError(
                f"Config of {type(self).__name__} does not have 'highway_type' attribute. "
                "Ensure model config includes highway_type."
            )
        return config.highway_type

    @property
    def is_highway_model(self) -> bool:
        return True

    def get_collate_fn(self):
        from data import collate_fn_formatted

        return collate_fn_formatted

    @contextmanager
    def early_exit_disabled(self):
        original = self.exit_threshold
        try:
            self.exit_threshold = 10.0
            yield
        finally:
            self.exit_threshold = original

    def forward_for_calibration(self, pixel_values: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Any:
        return self(pixel_values, labels=labels, return_exit_outputs=False)

    def compute_task_accuracy(self, outputs, labels: torch.Tensor) -> float:
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        if isinstance(logits, tuple):
            logits = logits[0]
        pred = torch.argmax(logits, dim=1)
        total = labels.shape[0]
        return (pred == labels).sum().item() / total


class HighwayEncoderMixin:
    def _init_highway_components(self, config):
        self._set_early_exit_position()
        self._init_highway_modules()
        self.set_early_exit_threshold(config.threshold)

        strategy = config.exit_strategy.lower()
        match strategy:
            case "confidence":
                self.score_func = self.confidence
            case "confidence_diff":
                self.score_func = self.confidence_diff
            case "entropy":
                self.score_func = self.entropy
            case _:
                raise ValueError(f"Unsupported exit strategy: {strategy}")

    def _init_highway_modules(self, config):
        raise NotImplementedError

    def _set_early_exit_position(self):
        raw_positions = getattr(self.config, "position_exits", None)
        if raw_positions is None:
            self.position_exits = None
            self.num_early_exits = 0
            logger.warning("No early exit positions specified.")
            return

        parsed_positions = None
        if isinstance(raw_positions, str):
            try:
                parsed_positions = ast.literal_eval(raw_positions)
            except (ValueError, SyntaxError):
                raise ValueError(f"Could not parse position_exits string: {raw_positions}")
        else:
            parsed_positions = raw_positions

        if isinstance(parsed_positions, dict):
            positions_1_based = sorted([int(k) for k in parsed_positions.keys()])
            self.position_exits = {int(k): int(v) for k, v in parsed_positions.items()}
        elif isinstance(parsed_positions, (list, tuple)):
            positions_1_based = sorted([int(p) for p in parsed_positions])
            self.position_exits = {pos: idx for idx, pos in enumerate(positions_1_based)}
        else:
            raise TypeError(f"Unsupported type for position_exits: {type(parsed_positions)}")

        self.num_early_exits = len(positions_1_based)
        if self.num_early_exits > 0:
            logger.info(f"Highway exits at positions (1-based): {positions_1_based}")

    def set_early_exit_threshold(self, threshold=None):
        if not hasattr(self, "num_early_exits"):
            raise ValueError("Please set early exit positions first.")

        match threshold:
            case None:
                self.early_exit_threshold = [0.8] * self.num_early_exits
            case float() | int():
                self.early_exit_threshold = [float(threshold)] * self.num_early_exits
            case str():
                parsed = ast.literal_eval(threshold)
                if isinstance(parsed, Iterable):
                    self.early_exit_threshold = list(parsed)
                else:
                    self.early_exit_threshold = [0.8] * self.num_early_exits
            case Iterable():
                self.early_exit_threshold = list(threshold)
            case _:
                self.early_exit_threshold = []

    @staticmethod
    def entropy(x):
        x = torch.softmax(x, dim=-1)
        x = x.clamp(min=1e-12)
        return -torch.sum(x * torch.log(x), dim=-1)

    @staticmethod
    def confidence(x):
        softmax = torch.softmax(x, dim=-1)
        return torch.max(softmax, dim=-1)[0]

    @staticmethod
    def confidence_diff(x):
        softmax = torch.softmax(x, dim=-1)
        top2, _ = torch.topk(softmax, 2, dim=-1)
        return top2[:, 0] - top2[:, 1]


class HighwayClassificationMixin(HighwayModelInterface, nn.Module):
    """
    Mixin for classification Highway models.

    Provides loss computation, teacher model management, and inherits
    the unified interface from HighwayModelInterface.

    Subclasses must implement:
        - main_model (property)
        - position_exits (property)
        - exit_threshold (property + setter)
        - total_layers (property)
    """

    _keys_to_ignore_on_save = ["teacher_model*", "full_model*"]
    _keys_to_ignore_on_load_missing = ["teacher_model*", "^full_model*"]
    _keys_to_ignore_on_load_unexpected = ["teacher_model*", "^full_model*"]

    def __init__(self):
        super().__init__()
        self.teacher_model = None
        self.register_buffer("step", torch.tensor(0, dtype=torch.long))

    def train(self, mode: bool = True):
        out = super().train(mode)
        # nn.Module.train() is recursive; keep teacher always in eval mode for distillation.
        if getattr(self, "teacher_model", None) is not None:
            self.teacher_model.eval()
        return out


    def _init_exit_positions(self):
        raise NotImplementedError

    def _calc_highway_weights(self):
        raise NotImplementedError

    def compute_loss(self, labels, logits, exit_outputs: ExitOutput, teacher_logits=None):
        def _cel_loss(logits, labels, label_smoothing=0.0):
            flat_logits = logits.view(-1, self.num_labels)
            flat_labels = labels.view(-1).long()

            flat_logits = torch.nan_to_num(flat_logits.float(), nan=0.0, posinf=100.0, neginf=-100.0).clamp(
                min=-100.0, max=100.0
            )
            loss = F.cross_entropy(
                flat_logits,
                flat_labels,
                label_smoothing=label_smoothing if self.training else 0.0,
                reduction="none",
            )
            return loss.mean()

        def _kl_loss(logits, teacher_logits):
            if isinstance(teacher_logits, (tuple, list)):
                if len(teacher_logits) == 0:
                    raise RuntimeError("teacher_logits is an empty tuple/list")
                teacher_logits = teacher_logits[0]
            if not isinstance(teacher_logits, torch.Tensor):
                raise TypeError(f"teacher_logits must be a torch.Tensor, got {type(teacher_logits)}")
            if logits.ndim != 2 or teacher_logits.ndim != 2:
                raise RuntimeError(
                    "KL distillation expects 2D logits [batch, num_labels]. "
                    f"Got student logits shape={tuple(logits.shape)}, teacher logits shape={tuple(teacher_logits.shape)}"
                )
            if logits.shape != teacher_logits.shape:
                raise RuntimeError(
                    "Teacher/student logits shape mismatch for KL distillation. "
                    f"student={tuple(logits.shape)} vs teacher={tuple(teacher_logits.shape)}. "
                    "Fix by using a teacher checkpoint with the same num_labels as the dataset (or load the teacher with matching num_labels)."
                )

            # Compute KL in FP32 to retain small probabilities under autocast.
            student_logits = torch.nan_to_num(logits.float(), nan=0.0, posinf=100.0, neginf=-100.0).clamp(
                min=-100.0, max=100.0
            )
            teacher_logits = torch.nan_to_num(
                teacher_logits.float(), nan=0.0, posinf=100.0, neginf=-100.0
            ).clamp(min=-100.0, max=100.0)
            loss = F.kl_div(
                F.log_softmax(student_logits, dim=-1),
                F.softmax(teacher_logits, dim=-1),
                reduction="none",
            )
            loss = loss.sum(-1)
            return loss.mean()

        cfg = self.config
        if labels is None:
            return None, {}

        loss_dict = {}
        schedule_distill_scale = float(getattr(self, "_teacher_distill_scale", 1.0))
        distill_loss_scale = float(getattr(cfg, "distill_loss_scale", 1.0))
        if distill_loss_scale < 0.0:
            raise ValueError(f"distill_loss_scale must be >= 0, got {distill_loss_scale}")
        distill_scale = schedule_distill_scale * distill_loss_scale
        teacher_configured = getattr(self, "teacher_model", None) is not None
        backbone_distill_coeff = float(cfg.backbone_distill_coeff) if teacher_configured else 0.0
        highway_distill_coeff = float(cfg.highway_distill_coeff) if teacher_configured else 0.0
        if not 0.0 <= backbone_distill_coeff <= 1.0:
            raise ValueError(f"backbone_distill_coeff must be in [0, 1], got {backbone_distill_coeff}")
        if not 0.0 <= highway_distill_coeff <= 1.0:
            raise ValueError(f"highway_distill_coeff must be in [0, 1], got {highway_distill_coeff}")

        include_backbone_loss = not bool(getattr(self, "_skip_frozen_backbone_loss", False))
        backbone_cel = _cel_loss(logits, labels) if include_backbone_loss else logits.sum() * 0.0
        loss_dict["backbone_cel_loss"] = backbone_cel.detach()
        backbone_loss = backbone_cel * (1.0 - backbone_distill_coeff)
        if teacher_logits is not None and include_backbone_loss:
            kl_loss_backbone = _kl_loss(logits, teacher_logits)
            backbone_loss = backbone_loss + distill_scale * backbone_distill_coeff * kl_loss_backbone
            loss_dict["backbone_kl_loss"] = kl_loss_backbone.detach()

        all_highway_logits = exit_outputs.all_highway_logits
        all_scores = exit_outputs.all_scores
        use_distill = teacher_logits is not None and highway_distill_coeff > 0
        stacked_logits = torch.stack(all_highway_logits, dim=0)
        stacked_scores = torch.stack(all_scores, dim=0)
        highway_losses, distill_losses, _ = vectorized_exit_losses(
            logits=stacked_logits,
            scores=stacked_scores,
            labels=labels,
            thresholds=self.exit_threshold,
            label_smoothing=cfg.label_smoothing,
            teacher_logits=teacher_logits if use_distill else None,
        )

        weighted_highway_losses = highway_losses * self.highway_weights
        highway_weight_sum = self.highway_weights.to(
            device=weighted_highway_losses.device,
            dtype=weighted_highway_losses.dtype,
        ).sum().clamp_min(1e-8)
        highway_cel = torch.nan_to_num(weighted_highway_losses, nan=0.0).sum() / highway_weight_sum
        loss_dict["highway_cel_loss"] = highway_cel.detach()
        if distill_losses is not None:
            weighted_distill_losses = distill_losses * self.highway_weights
            highway_kl = torch.nan_to_num(weighted_distill_losses, nan=0.0).sum() / highway_weight_sum
            loss_dict["highway_kl_loss"] = highway_kl.detach()
        else:
            highway_kl = highway_cel.new_zeros(())

        # Scale intermittent teacher updates by their interval to preserve the expected KL loss.
        highway_loss = highway_cel * (1.0 - highway_distill_coeff)
        if teacher_logits is not None:
            highway_loss = highway_loss + distill_scale * highway_distill_coeff * highway_kl

        self.step.add_(1)
        if cfg.train_strategy == "alternating":
            mixed_loss = highway_loss * cfg.highway_loss_coeff + backbone_loss * (1 - cfg.highway_loss_coeff)
            total_loss = torch.where(self.step % 2 == 0, backbone_loss, mixed_loss)
        else:
            total_loss = highway_loss * cfg.highway_loss_coeff + backbone_loss * (1 - cfg.highway_loss_coeff)

        return total_loss, loss_dict

    def set_teacher_model(self, teacher_model):
        """Set teacher model for distillation"""
        self.teacher_model = teacher_model.to(self.device)
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False

    def remove_teacher_model(self):
        """Remove teacher model"""
        if hasattr(self, "teacher_model") and self.teacher_model is not None:
            del self.teacher_model
            self.teacher_model = None
