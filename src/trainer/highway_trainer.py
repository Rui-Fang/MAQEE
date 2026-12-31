"""Trainer for models with intermediate classifiers."""

import re
import os
from functools import partial
from typing import Any, Dict, List, Optional, Union

import datasets
import torch
import torch.nn as nn
from loguru import logger
from transformers import Trainer
from transformers.trainer_utils import seed_worker
from torch.utils.data import DataLoader, Dataset

from .callbacks import ExitLayerStatsCallback, ModelStatsCallback
from .simulate_mixin import SimulateMixin


class HighwayTrainer(Trainer, SimulateMixin):
    """
    Modern Highway Trainer implementation.

    Inherits from transformers.Trainer and uses callbacks for extensibility.
    Only overrides necessary methods like compute_loss and create_optimizer.
    """

    def __init__(self, *args, **kwargs):
        self._persistent_dataloaders: list[tuple[bool, DataLoader]] = []

        super().__init__(*args, **kwargs)
        self._add_highway_callbacks()

    @property
    def tokenizer(self):
        return getattr(self, "_tokenizer", None)

    @tokenizer.setter
    def tokenizer(self, value):
        self._tokenizer = value

    def _add_highway_callbacks(self):
        """Add highway-specific callbacks if they're not already present."""
        callback_types = [type(cb) for cb in self.callback_handler.callbacks]

        if ExitLayerStatsCallback not in callback_types:
            self.add_callback(ExitLayerStatsCallback())

        if ModelStatsCallback not in callback_types:
            self.add_callback(ModelStatsCallback())

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Include the optimizer step in every console/callback metric payload."""
        logs = dict(logs)
        logs["step"] = int(getattr(self.state, "global_step", 0) or 0)
        super().log(logs, start_time=start_time)

    def _get_dataloader(
        self,
        dataset: Dataset,
        description: str,
        batch_size: int,
        sampler_fn=None,
        is_training: bool = False,
        dataloader_key: str | None = None,
    ) -> DataLoader:
        """Build a loader without streaming-worker head-of-line blocking.

        Upstream Trainer only applies ``prefetch_factor`` to map-style datasets.
        ImageNet Parquet is streamed as an IterableDataset, so that silently
        falls back to a shallow queue. Training also does not require batches
        to be returned in worker-dispatch order.
        """
        data_collator = self.data_collator
        if isinstance(dataset, datasets.Dataset):
            dataset = self._remove_unused_columns(dataset, description=description)
        else:
            data_collator = self._get_collator_with_removed_columns(self.data_collator, description=description)

        if is_training:
            num_workers = int(self.args.dataloader_num_workers)
            persistent_workers = bool(self.args.dataloader_persistent_workers)
            prefetch_factor = int(self.args.dataloader_prefetch_factor or 2)
        else:
            num_workers = int(
                getattr(self.args, "eval_dataloader_num_workers", self.args.dataloader_num_workers)
            )
            persistent_workers = bool(
                getattr(
                    self.args,
                    "eval_dataloader_persistent_workers",
                    self.args.dataloader_persistent_workers,
                )
            )
            prefetch_factor = int(
                getattr(
                    self.args,
                    "eval_dataloader_prefetch_factor",
                    self.args.dataloader_prefetch_factor,
                )
                or 2
            )
        should_fork = torch.backends.mps.is_available() and num_workers > 1
        dataloader_params = {
            "batch_size": batch_size,
            "collate_fn": data_collator,
            "num_workers": num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": persistent_workers,
            "multiprocessing_context": "fork" if should_fork else None,
        }
        if num_workers > 0:
            dataloader_params["prefetch_factor"] = prefetch_factor
            dataloader_params["in_order"] = not is_training

        if not isinstance(dataset, torch.utils.data.IterableDataset):
            if sampler_fn is not None:
                dataloader_params["sampler"] = sampler_fn(dataset)
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            if is_training:
                dataloader_params["worker_init_fn"] = partial(
                    seed_worker,
                    num_workers=num_workers,
                    rank=self.args.process_index,
                )

        dataloader = self.accelerator.prepare(DataLoader(dataset, **dataloader_params))
        if persistent_workers:
            self._persistent_dataloaders.append((is_training, dataloader))
        if dataloader_key is not None and persistent_workers:
            if hasattr(self, "_eval_dataloaders"):
                self._eval_dataloaders[dataloader_key] = dataloader
            else:
                self._eval_dataloaders = {dataloader_key: dataloader}
        return dataloader

    @staticmethod
    def _shutdown_dataloader(loader: Any) -> bool:
        """Shut down workers for a DataLoader, including Accelerate wrappers."""
        seen: set[int] = set()
        current = loader
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            iterator = getattr(current, "_iterator", None)
            if iterator is not None:
                shutdown = getattr(iterator, "_shutdown_workers", None)
                if callable(shutdown):
                    shutdown()
                    current._iterator = None
                    return True
            current = getattr(current, "base_dataloader", None)
        return False

    def release_dataloader_workers(
        self,
        *,
        training: bool = True,
        evaluation: bool = True,
    ) -> int:
        """Release persistent worker pools before memory-heavy post-processing."""
        retained: list[tuple[bool, DataLoader]] = []
        released = 0
        for is_training, loader in self._persistent_dataloaders:
            should_release = training if is_training else evaluation
            if should_release:
                released += int(self._shutdown_dataloader(loader))
            else:
                retained.append((is_training, loader))
        self._persistent_dataloaders = retained

        if evaluation and hasattr(self, "_eval_dataloaders"):
            for loader in self._eval_dataloaders.values():
                released += int(self._shutdown_dataloader(loader))
            self._eval_dataloaders.clear()

        if released:
            logger.info("Released {} persistent DataLoader worker pool(s).", released)
        return released

    def remove_teacher_model(self):
        """Remove teacher model from the main model."""
        self.model.remove_teacher_model()

    def compute_loss(
        self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]], return_outputs: bool = False, **kwargs
    ):
        """
        Compute loss with support for highway models.

        Handles detailed losses and integrates with callback system.
        """

        outputs = model(**inputs)
        loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
        self._fail_fast_on_nonfinite_outputs(loss=loss, outputs=outputs)

        if hasattr(outputs, "loss_dict") and outputs.loss_dict is not None:
            self.state.loss_dict = outputs.loss_dict
        else:
            self.state.loss_dict = None

        return (loss, outputs) if return_outputs else loss

    def training_step(self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]], *args, **kwargs):
        if os.getenv("MAQEE_DEBUG_NONFINITE", "0") == "1" and self._should_check_grad_health():
            with torch.autograd.detect_anomaly(check_nan=True):
                loss = super().training_step(model, inputs, *args, **kwargs)
        else:
            loss = super().training_step(model, inputs, *args, **kwargs)
        self._fail_fast_on_nonfinite(loss=loss)
        self._fail_fast_on_nonfinite_grads(model)
        return loss

    def _should_check_grad_health(self) -> bool:
        step = int(getattr(self.state, "global_step", 0) or 0)
        if step < 5:
            return True
        logging_steps = int(getattr(self.args, "logging_steps", 0) or 0)
        return bool(logging_steps) and step % logging_steps == 0

    def _fail_fast_on_nonfinite(self, *, loss: Any) -> None:
        if not self._should_check_grad_health():
            return
        if isinstance(loss, torch.Tensor):
            if not torch.isfinite(loss.detach()).all():
                step = int(getattr(self.state, "global_step", 0) or 0)
                raise RuntimeError(f"Non-finite loss detected at global_step={step}: {loss}")

    def _fail_fast_on_nonfinite_outputs(self, *, loss: Any, outputs: Any) -> None:
        if not self._should_check_grad_health():
            return

        checks: List[tuple[str, torch.Tensor]] = []
        if isinstance(loss, torch.Tensor):
            checks.append(("loss", loss))

        logits = getattr(outputs, "logits", None)
        if isinstance(logits, tuple) and logits:
            logits = logits[0]
        if isinstance(logits, torch.Tensor):
            checks.append(("logits", logits))

        loss_dict = getattr(outputs, "loss_dict", None)
        if isinstance(loss_dict, dict):
            for key, value in loss_dict.items():
                if isinstance(value, torch.Tensor):
                    checks.append((f"loss_dict.{key}", value))

        bad = []
        for name, tensor in checks:
            detached = tensor.detach()
            if not torch.isfinite(detached).all():
                finite = torch.isfinite(detached)
                finite_ratio = finite.float().mean().item() if detached.numel() else 1.0
                finite_values = detached[finite]
                if finite_values.numel():
                    min_value = finite_values.float().min().item()
                    max_value = finite_values.float().max().item()
                else:
                    min_value = float("nan")
                    max_value = float("nan")
                bad.append(f"{name}(finite_ratio={finite_ratio:.6f}, min={min_value:.6g}, max={max_value:.6g})")

        if bad:
            step = int(getattr(self.state, "global_step", 0) or 0)
            raise RuntimeError(f"Non-finite forward output detected at global_step={step}: {bad}")

    def _fail_fast_on_nonfinite_grads(self, model: nn.Module) -> None:
        if not self._should_check_grad_health():
            return

        bad: List[str] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is None:
                continue
            grad = param.grad
            if not torch.isfinite(grad).all():
                finite = torch.isfinite(grad)
                finite_ratio = finite.float().mean().item() if grad.numel() else 1.0
                finite_values = grad.detach()[finite]
                if finite_values.numel():
                    min_value = finite_values.float().min().item()
                    max_value = finite_values.float().max().item()
                else:
                    min_value = float("nan")
                    max_value = float("nan")
                bad.append(f"{name}(finite_ratio={finite_ratio:.6f}, min={min_value:.6g}, max={max_value:.6g})")
                if len(bad) >= 10:
                    break

        if bad:
            step = int(getattr(self.state, "global_step", 0) or 0)
            raise RuntimeError(
                "Non-finite gradients detected at global_step={}: {}. "
                "This is the root cause of grad_norm=nan; inspect the first offending module.".format(step, bad)
            )

    def create_optimizer(self):
        """
        Create optimizer with highway-specific parameter grouping.

        - Highway params get boosted learning rate
        - Layer-wise learning rate decay for transformer layers
        - Other params use base learning rate
        """
        logger.info("Creating optimizer...")
        if self.optimizer is not None:
            return self.optimizer

        model = self.model
        base_lr = float(self.args.learning_rate)
        highway_lr_factor = getattr(self.args, "highway_lr_factor", 10.0)
        highway_lr = base_lr * highway_lr_factor
        weight_decay = float(self.args.weight_decay)
        layer_decay = float(getattr(self.args, "layer_decay", 1.0))

        total_layers = self._get_total_layers(model)

        highway_params: List[nn.Parameter] = []
        layer_param_buckets: Dict[int, List[nn.Parameter]] = {}
        others_params: List[nn.Parameter] = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            if "highway" in name:
                highway_params.append(param)
            else:
                layer_id = self._extract_layer_id(name)
                if layer_id is None:
                    others_params.append(param)
                else:
                    layer_param_buckets.setdefault(layer_id, []).append(param)

        optimizer_grouped_parameters: List[Dict[str, Any]] = []

        if highway_params:
            optimizer_grouped_parameters.append(
                {"params": highway_params, "lr": highway_lr, "weight_decay": weight_decay}
            )

        if layer_param_buckets and total_layers is not None:
            for layer_id, params in sorted(layer_param_buckets.items()):
                decay_factor = layer_decay ** (total_layers - 1 - layer_id)
                lr = base_lr * decay_factor
                optimizer_grouped_parameters.append({"params": params, "lr": lr, "weight_decay": weight_decay})

        if others_params:
            optimizer_grouped_parameters.append({"params": others_params, "lr": base_lr, "weight_decay": weight_decay})

        if not optimizer_grouped_parameters:
            all_params = [p for p in model.parameters() if p.requires_grad]
            optimizer_grouped_parameters = [{"params": all_params, "lr": base_lr, "weight_decay": weight_decay}]

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        self._log_optimizer_info(highway_params, layer_param_buckets, others_params, base_lr, highway_lr, layer_decay)

        logger.info("Optimizer created.")
        return self.optimizer

    def _get_total_layers(self, model: nn.Module) -> int:
        """Get total number of layers from model."""
        total_layers = getattr(model, "total_layers", None)
        if total_layers is not None:
            return int(total_layers)

        config = getattr(model, "config", None)
        if config is not None:
            total_layers = getattr(config, "num_hidden_layers", None)
            if total_layers is not None:
                return int(total_layers)

        raise ValueError("Total layers not found in model or config.")

    def _extract_layer_id(self, param_name: str) -> Optional[int]:
        """Extract layer ID from parameter name."""
        patterns = [
            r"(?:^|\.)encoder\.layer\.(\d+)\.",
            r"\bblocks\.(\d+)\.",
            r"swin\.encoder\.layers\.(\d+)\.",
            r"deit\.encoder\.layer\.(\d+)\.",
        ]

        for pattern in patterns:
            match = re.search(pattern, param_name)
            if match:
                return int(match.group(1))

        return None

    def _log_optimizer_info(
        self,
        highway_params: List[nn.Parameter],
        layer_param_buckets: Dict[int, List[nn.Parameter]],
        others_params: List[nn.Parameter],
        base_lr: float,
        highway_lr: float,
        layer_decay: float,
    ):
        """Log optimizer parameter group information."""
        try:
            msg = (
                f"Optimizer created with parameter groups: "
                f"highway={len(highway_params)}, "
                f"layer_buckets={len(layer_param_buckets)}, "
                f"others={len(others_params)}; "
                f"base_lr={base_lr}, highway_lr={highway_lr}, layer_decay={layer_decay}"
            )
            logger.info(msg)
        except Exception as e:
            logger.warning(f"Failed to log optimizer info: {e}")
