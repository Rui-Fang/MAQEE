"""Set up datasets, models, trainers and experiment outputs."""

import logging
import os
import warnings
from typing import Optional, Tuple

import torch
from datasets import DatasetDict
from loguru import logger
from PIL import Image
from transformers import (
    AutoModelForImageClassification,
    DeiTForImageClassification,
    set_seed,
    SwinForImageClassification,
)
from transformers.trainer_utils import get_last_checkpoint

from args import ConfigManager, QuantArguments
from data import DataPipeline
from models import ModelFactory
from trainer import TrainerFactory, HighwayTrainer

from .output_manager import OutputManager

logging.getLogger("transformers.configuration_utils").setLevel(logging.ERROR)

_original_getexif = Image.Image.getexif


def _safe_getexif(self, *args, **kwargs):
    try:
        return _original_getexif(self, *args, **kwargs)
    except UnicodeDecodeError as e:
        warnings.warn(
            f"[MonkeyPatch] Skip EXIF decode error for {getattr(self, 'filename', '<unknown>')}: {e}",
            stacklevel=2,
        )
        return {}


Image.Image.getexif = _safe_getexif  # type: ignore
warnings.filterwarnings(
    "ignore",
    message=r"Metadata Warning.*",
    category=UserWarning,
    module=r"PIL\.TiffImagePlugin",
)
warnings.filterwarnings(
    "ignore",
    message=r"Corrupt EXIF data\.",
    category=UserWarning,
    module=r"PIL\.TiffImagePlugin",
)
warnings.filterwarnings(
    "ignore",
    message=r"Please use the new API settings to control TF32 behavior.*",
    category=UserWarning,
    module=r"torch(?:\.backends\.cuda)?",
)


class ExperimentHelper:
    """
    Facade for experiment setup and management.

    This class provides a unified interface for setting up experiments,
    including configuration, data, model, and trainer initialization.
    It delegates to specialized components while maintaining a simple API.
    """

    def __init__(
        self,
        parser_classes: Tuple,
        default_config_path: Optional[str] = None,
        pipeline_stage: Optional[str] = None,
    ) -> None:
        """
        Initialize the ExperimentHelper.

        Args:
            parser_classes: Tuple of argument dataclass types
            default_config_path: Default config file path
            pipeline_stage: Pipeline stage name (e.g., stage1_fp)
        """
        self._config_manager = ConfigManager(parser_classes, default_config_path)
        self.args_tuple = self._config_manager.parse()
        self._resolved_cfg = self._config_manager.resolved_config

        if QuantArguments in parser_classes:
            self.quantize = True
            self.model_args, self.data_args, self.training_args, self.quant_args = self.args_tuple
        else:
            self.quantize = False
            self.model_args, self.data_args, self.training_args = self.args_tuple
            self.quant_args = None

        self.pipeline_stage = pipeline_stage

        self._output_manager = OutputManager(
            dataset_name=self.data_args.dataset_name,
            backbone="vit_large" if "vit-large-" in (self.model_args.config_name or "") else self.model_args.backbone,
            stage=pipeline_stage,
            run_name=self.training_args.run_name,
            root_dir=self.training_args.output_dir or "out/train",
            quant_args=self.quant_args,
        )

        self.base_output_dir = self._output_manager.setup()
        self.training_args.output_dir = self.base_output_dir

        self._output_manager.save_config(self._resolved_cfg, self._config_manager.as_dict())

        logger.warning(f"Run_name: {self.training_args.run_name}")
        logger.info(f"Output dir: {self.base_output_dir}")
        logger.info(f"Model: {self.model_args.model_name_or_path}")
        logger.info(f"Dataset: {self.data_args.dataset_name}")
        logger.info(f"Device: {self.training_args.device}")
        logger.info(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not Set')}")

        set_seed(self.training_args.seed)

        self._data_pipeline: Optional[DataPipeline] = None

    def get_args(self) -> Tuple:
        """Get the parsed arguments tuple."""
        return (self.model_args, self.data_args, self.training_args, self.quant_args)

    def get_base_output_dir(self) -> str:
        """Get the base output directory path."""
        return self.base_output_dir

    @staticmethod
    def load_ckpt(ckpt_path: str, device: str = "cpu"):
        """Load a checkpoint from file."""
        return ConfigManager.load_ckpt(ckpt_path, device)

    def prepare_data_and_processor(self, image_processor_class=None) -> DatasetDict:
        """
        Prepare dataset with transforms and image processor.

        Args:
            image_processor_class: Optional override for processor class

        Returns:
            Prepared dataset dictionary
        """
        self._data_pipeline = DataPipeline(self.data_args, self.model_args, self.training_args)
        dataset = self._data_pipeline.prepare(image_processor_class)

        self.labels = self._data_pipeline.labels
        self.label2id = self._data_pipeline.label2id
        self.id2label = self._data_pipeline.id2label
        self.image_processor = self._data_pipeline.image_processor

        return dataset

    def prepare_highway_model_config(self):
        """Build model config using the backbone factory."""
        labels_meta = (
            self._data_pipeline.get_labels_meta()
            if self._data_pipeline
            else {
                "num_labels": len(self.labels) if hasattr(self, "labels") else 0,
                "label2id": getattr(self, "label2id", None),
                "id2label": getattr(self, "id2label", None),
            }
        )
        config = ModelFactory.build_config(self.model_args, labels_meta, self.training_args.bf16)
        return config

    def get_highway_model(self, config):
        """Build and return the highway model."""
        model = ModelFactory.build_model(self.model_args, config, self.training_args.bf16)
        with open(f"{self.base_output_dir}/model_summary.txt", "w") as f:
            f.write(str(model))
        return model.cpu()

    def setup_highwaytrainer(
        self,
        model,
        dataset,
        trainer_cls=None,
        trainer_kwargs: Optional[dict] = None,
    ) -> HighwayTrainer:
        """
        Create and configure a HighwayTrainer.

        Args:
            model: The model to train
            dataset: Dataset dictionary

        Returns:
            Configured HighwayTrainer
        """
        if self._data_pipeline is None:
            raise RuntimeError("Must call prepare_data_and_processor before setup_highwaytrainer")

        trainer = TrainerFactory.create(
            model=model,
            training_args=self.training_args,
            dataset=dataset,
            data_pipeline=self._data_pipeline,
            freeze_backbone=self.model_args.freeze_backbone,
            freeze_backbone_keep_layernorm=getattr(self.model_args, "freeze_backbone_keep_layernorm", False),
            backbone_freeze_epoch=self.model_args.backbone_freeze_epoch,
            backbone_freeze_steps=getattr(self.model_args, "backbone_freeze_steps", None),
            backbone_unfreeze_pattern=getattr(self.model_args, "backbone_unfreeze_pattern", r"highway"),
            local_torch_compile=getattr(self.model_args, "local_torch_compile", False),
            local_torch_compile_mode=getattr(self.model_args, "local_torch_compile_mode", "default"),
            local_torch_compile_cudagraphs=getattr(
                self.model_args, "local_torch_compile_cudagraphs", False
            ),
            local_torch_compile_teacher=getattr(self.model_args, "local_torch_compile_teacher", True),
            local_torch_compile_scope=getattr(self.model_args, "local_torch_compile_scope", "blocks"),
            trainable_weight_quant_cache=getattr(self.model_args, "trainable_weight_quant_cache", False),
            teacher_distill_interval=getattr(self.model_args, "teacher_distill_interval", 1),
            early_stopping_enabled=bool(getattr(self.model_args, "early_stopping_enabled", True)),
            posthoc_threshold_sweep_enabled=bool(
                getattr(self.model_args, "posthoc_threshold_sweep_enabled", True)
            ),
            early_stopping_target_acc=float(getattr(self.model_args, "target_acc", 0.87)),
            early_stopping_patience=int(getattr(self.model_args, "early_stopping_patience", 3)),
            early_stopping_threshold_min=float(
                getattr(self.model_args, "early_stopping_threshold_min", 0.6)
            ),
            early_stopping_threshold_max=float(
                getattr(self.model_args, "early_stopping_threshold_max", 1.0)
            ),
            early_stopping_threshold_steps=int(
                getattr(self.model_args, "early_stopping_threshold_steps", 21)
            ),
            sample_lr_reference_max_steps=getattr(self.model_args, "sample_lr_reference_max_steps", None),
            sample_lr_switch_step=getattr(self.model_args, "sample_lr_switch_step", None),
            sample_lr_step_scale=getattr(self.model_args, "sample_lr_step_scale", 1.0),
            sample_lr_batch_scale=getattr(self.model_args, "sample_lr_batch_scale", 1.0),
            trainer_cls=trainer_cls,
            trainer_kwargs=trainer_kwargs,
        )

        return trainer

    def prepare_teacher_model(self):
        """Load and prepare teacher model for distillation."""
        match (self.model_args.backbone.lower(), self.data_args.dataset_name.lower()):
            case ("deit", dataset) if "cifar" in dataset:
                teacher_type = DeiTForImageClassification
            case ("swin", dataset) if "cifar" in dataset:
                teacher_type = SwinForImageClassification
            case _:
                teacher_type = AutoModelForImageClassification

        teacher_ckpt_path = self.model_args.teacher_model_ckpt
        logger.info(f"Loading teacher FP model from {teacher_ckpt_path}")

        if not hasattr(self, "labels") or self.labels is None:
            raise RuntimeError(
                "Labels metadata is missing; call prepare_data_and_processor() before prepare_teacher_model()."
            )

        teacher_model = teacher_type.from_pretrained(
            teacher_ckpt_path,
            from_tf=bool(".ckpt" in teacher_ckpt_path),
            cache_dir=self.model_args.cache_dir,
            ignore_mismatched_sizes=self.model_args.ignore_mismatched_sizes,
            num_labels=len(self.labels),
            label2id=getattr(self, "label2id", None),
            id2label=getattr(self, "id2label", None),
        )

        if teacher_type is DeiTForImageClassification and os.path.isdir(teacher_ckpt_path):
            # Highway checkpoints name the class-token head cls_classifier.
            state = ModelFactory._load_and_clean_state_dict(teacher_ckpt_path)
            if state is not None and "cls_classifier.weight" in state:
                teacher_model.classifier.load_state_dict({
                    "weight": state["cls_classifier.weight"],
                    "bias": state["cls_classifier.bias"],
                })

        logger.info(f"Loaded teacher FP model from {teacher_ckpt_path}")
        return teacher_model.eval().to(self.training_args.device)

    @torch.no_grad()
    def teacher_sanity_test(
        self,
        *,
        trainer: HighwayTrainer,
        teacher_model,
        max_batches: int = 2,
    ) -> float:
        if teacher_model is None:
            raise ValueError("teacher_model is None")
        if max_batches <= 0:
            raise ValueError(f"max_batches must be > 0, got {max_batches}")

        if not hasattr(self, "labels") or self.labels is None:
            raise RuntimeError(
                "Labels metadata is missing; call prepare_data_and_processor() before teacher_sanity_test()."
            )

        expected_num_labels = len(self.labels)
        teacher_num_labels = getattr(getattr(teacher_model, "config", None), "num_labels", None)
        if teacher_num_labels is not None and int(teacher_num_labels) != int(expected_num_labels):
            raise RuntimeError(
                "Teacher config num_labels mismatch: "
                f"teacher.config.num_labels={teacher_num_labels} expected={expected_num_labels}. "
                f"teacher_ckpt={getattr(self.model_args, 'teacher_model_ckpt', None)} "
                f"dataset={getattr(self.data_args, 'dataset_name', None)}"
            )

        try:
            teacher_device = next(teacher_model.parameters()).device
        except StopIteration:
            teacher_device = torch.device(self.training_args.device)

        total = 0
        correct = 0

        # Sample directly to avoid leaving a partially consumed worker pool.
        dataset = getattr(trainer, "eval_dataset", None) or getattr(trainer, "train_dataset", None)
        if dataset is None:
            raise RuntimeError("Trainer has no eval_dataset/train_dataset for teacher sanity test")

        data_collator = getattr(trainer, "data_collator", None)
        if data_collator is None:
            raise RuntimeError("Trainer has no data_collator; cannot build batches for teacher sanity test")

        batch_size = (
            int(getattr(trainer.args, "per_device_eval_batch_size", 0) or 0)
            or int(getattr(trainer.args, "per_device_train_batch_size", 0) or 0)
            or 8
        )
        if batch_size <= 0:
            raise RuntimeError(f"Invalid batch_size resolved for teacher sanity test: {batch_size}")

        cap = batch_size * max_batches
        if hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
            num_samples = len(dataset)
            if num_samples <= 0:
                raise RuntimeError("Dataset length is 0; cannot run teacher sanity test")
            cap = min(num_samples, cap)
            example_iterator = (dataset[i] for i in range(cap))
        else:
            from itertools import islice

            example_iterator = iter(islice(iter(dataset), cap))

        for _ in range(max_batches):
            examples = []
            for _ in range(batch_size):
                try:
                    examples.append(next(example_iterator))
                except StopIteration:
                    break
            if not examples:
                break
            batch = data_collator(examples)

            if not isinstance(batch, dict):
                raise TypeError(f"Expected collated batch to be dict, got {type(batch)}")

            if "pixel_values" not in batch:
                raise RuntimeError(
                    f"Teacher sanity test expects 'pixel_values' in batch, got keys={list(batch.keys())}"
                )

            labels = batch.get("labels", None)
            teacher_inputs = {"pixel_values": batch["pixel_values"].to(teacher_device, non_blocking=False)}
            if labels is not None and isinstance(labels, torch.Tensor):
                teacher_inputs["labels"] = labels.to(teacher_device, non_blocking=False)

            if hasattr(teacher_model, "early_exit_disabled"):
                with teacher_model.early_exit_disabled():
                    outputs = teacher_model(**teacher_inputs)
            else:
                outputs = teacher_model(**teacher_inputs)
            logits = getattr(outputs, "logits", None)
            if logits is None:
                raise RuntimeError(f"Teacher model output has no logits attribute: type={type(outputs)}")

            if isinstance(logits, (tuple, list)):
                if len(logits) == 0:
                    raise RuntimeError("Teacher logits is an empty tuple/list")
                logits = logits[0]

            if not isinstance(logits, torch.Tensor):
                raise TypeError(f"Teacher logits must be a torch.Tensor, got {type(logits)}")

            if logits.ndim != 2:
                raise RuntimeError(f"Expected teacher logits to be 2D [B, C], got shape={tuple(logits.shape)}")
            if logits.shape[-1] != expected_num_labels:
                raise RuntimeError(
                    "Teacher logits last dim mismatch: "
                    f"got C={logits.shape[-1]} expected={expected_num_labels}. "
                    f"teacher_ckpt={getattr(self.model_args, 'teacher_model_ckpt', None)}"
                )
            if not torch.isfinite(logits).all():
                raise RuntimeError("Teacher logits contains NaN/Inf")

            if labels is None or not isinstance(labels, torch.Tensor):
                continue

            if labels.ndim > 1:
                labels = labels.argmax(dim=-1)
            labels = labels.to(device=logits.device, dtype=torch.long)

            pred = logits.argmax(dim=-1)
            if pred.shape != labels.shape:
                raise RuntimeError(
                    f"Teacher pred/labels shape mismatch: pred={tuple(pred.shape)} labels={tuple(labels.shape)}"
                )

            total += int(labels.numel())
            correct += int((pred == labels).sum().item())

        if total == 0:
            logger.warning(
                "Teacher sanity test: no labels found in batches; skipped accuracy computation. "
                "(Will still fail fast on shape mismatch.)"
            )
            return float("nan")

        top1 = correct / total
        logger.info(
            f"Teacher sanity test: top1={top1:.4f} on {total} samples "
            f"(max_batches={max_batches}, teacher_ckpt={getattr(self.model_args, 'teacher_model_ckpt', None)})"
        )
        return float(top1)

    def check_output_dir_and_checkpoint(self):
        """Check for existing checkpoints and handle resume logic."""
        last_checkpoint = None

        if (
            os.path.isdir(self.base_output_dir)
            and self.training_args.do_train
            and not self.training_args.overwrite_output_dir
        ):
            last_checkpoint = get_last_checkpoint(self.base_output_dir)
            if last_checkpoint is None and len(os.listdir(self.base_output_dir)) > 1:
                logger.warning(
                    f"Output directory ({self.base_output_dir}) is not empty but no checkpoint was found. "
                    "Training will start from scratch unless --resume_from_checkpoint is set."
                )
            elif last_checkpoint is not None and self.training_args.resume_from_checkpoint is None:
                logger.info(
                    f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, "
                    "change the `--output_dir` parent, or add `--overwrite_output_dir` to train from scratch."
                )

        if self.training_args.overwrite_output_dir and last_checkpoint:
            logger.info(f"overwrite_output_dir is True. Will not resume from {last_checkpoint} in output_dir.")
            last_checkpoint = None

        if self.training_args.resume_from_checkpoint is not None:
            logger.info(f"Explicitly resuming from checkpoint: {self.training_args.resume_from_checkpoint}")
            if not os.path.exists(self.training_args.resume_from_checkpoint):
                logger.error(
                    f"Specified resume_from_checkpoint does not exist: {self.training_args.resume_from_checkpoint}"
                )

        return last_checkpoint

    def run_train(self, trainer, last_checkpoint_detected=None):
        """
        Run training with checkpoint resumption support.

        Args:
            trainer: The trainer instance
            last_checkpoint_detected: Previously detected checkpoint path

        Returns:
            Training result or None if interrupted
        """
        checkpoint_to_resume = None
        if self.training_args.resume_from_checkpoint is not None:
            checkpoint_to_resume = self.training_args.resume_from_checkpoint
            if not os.path.exists(checkpoint_to_resume):
                # Checkpoint rotation can remove the requested checkpoint before a restart.
                latest_checkpoint = get_last_checkpoint(str(trainer.args.output_dir))
                if latest_checkpoint is not None:
                    logger.warning(
                        "Requested checkpoint {} no longer exists; resuming from latest checkpoint {}.",
                        checkpoint_to_resume,
                        latest_checkpoint,
                    )
                    checkpoint_to_resume = latest_checkpoint
        elif last_checkpoint_detected is not None and not self.training_args.overwrite_output_dir:
            checkpoint_to_resume = last_checkpoint_detected

        if checkpoint_to_resume:
            logger.info(f"Attempting to resume training from {checkpoint_to_resume}")

        try:
            train_result = trainer.train(resume_from_checkpoint=checkpoint_to_resume)
            trainer.log_metrics("train", train_result.metrics)
            trainer.save_metrics("train", train_result.metrics)
        except KeyboardInterrupt:
            logger.warning("Training interrupted.")
            train_result = None

        trainer.save_model()
        trainer.save_state()

        self._output_manager.cleanup_checkpoints(trainer)

        return train_result


    def encoder_config(self, model):
        """Get encoder config from model."""
        return model.main_model.encoder.config
