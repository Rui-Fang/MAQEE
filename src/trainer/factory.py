"""
Trainer Factory - Build and configure HighwayTrainer instances.

This module provides a factory for creating HighwayTrainer with appropriate
callbacks, metrics, and configuration based on task type.
"""

from functools import partial
from typing import List, Optional


from .highway_trainer import HighwayTrainer, ModelStatsCallback
from .callbacks import (
    BackboneFreezingCallback,
    DetailedLossesCallback,
    EarlyStoppingCallback,
    LocalCompileCallback,
    RuntimeIntervalCallback,
    SampleAwareCosineCallback,
    TeacherDistillationScheduleCallback,
    TrainableWeightCacheCallback,
)
from .metrics_exit import compute_metrics_with_exit, preprocess_logits_for_metrics


class TrainerFactory:
    """
    Factory for creating and configuring HighwayTrainer instances.

    This class encapsulates the complex logic of setting up a trainer with
    the appropriate callbacks, metrics, and freezing configuration.
    """

    @staticmethod
    def create(
        model,
        training_args,
        dataset,
        data_pipeline,
        callbacks: Optional[List] = None,
        freeze_backbone: bool = False,
        freeze_backbone_keep_layernorm: bool = False,
        backbone_freeze_epoch: Optional[int] = None,
        backbone_freeze_steps: Optional[int] = None,
        backbone_unfreeze_pattern: str = r"highway",
        local_torch_compile: bool = False,
        local_torch_compile_mode: str = "default",
        local_torch_compile_cudagraphs: bool = False,
        local_torch_compile_teacher: bool = True,
        local_torch_compile_scope: str = "blocks",
        trainable_weight_quant_cache: bool = False,
        teacher_distill_interval: int = 1,
        early_stopping_enabled: bool = True,
        posthoc_threshold_sweep_enabled: bool = True,
        early_stopping_target_acc: float = 0.87,
        early_stopping_patience: int = 3,
        early_stopping_threshold_min: float = 0.6,
        early_stopping_threshold_max: float = 1.0,
        early_stopping_threshold_steps: int = 21,
        sample_lr_reference_max_steps: Optional[int] = None,
        sample_lr_switch_step: Optional[int] = None,
        sample_lr_step_scale: float = 1.0,
        sample_lr_batch_scale: float = 1.0,
        trainer_cls=None,
        trainer_kwargs: Optional[dict] = None,
    ) -> HighwayTrainer:
        """
        Create a configured HighwayTrainer.

        Args:
            model: The model to train
            training_args: HuggingFace TrainingArguments
            dataset: Dataset dictionary with train/validation splits
            data_pipeline: DataPipeline instance with processor and task info
            callbacks: Optional list of additional callbacks
            freeze_backbone: Whether to freeze backbone parameters
            backbone_freeze_epoch: Steps between unfreezing layers

        Returns:
            Configured HighwayTrainer instance
        """
        trainer_callbacks = list(callbacks) if callbacks is not None else []

        # Freezing before optimizer creation would exclude parameters needed after unfreezing.
        if freeze_backbone:
            backbone_callback = BackboneFreezingCallback(
                unfreeze_epoch=backbone_freeze_epoch,
                unfreeze_step=backbone_freeze_steps,
                freeze_at_start=True,
                keep_layernorm=freeze_backbone_keep_layernorm,
                unfreeze_pattern=backbone_unfreeze_pattern,
                output_dir=training_args.output_dir,
            )
            trainer_callbacks.append(backbone_callback)
        if trainable_weight_quant_cache:
            trainer_callbacks.append(TrainableWeightCacheCallback())
        if int(teacher_distill_interval) > 1:
            trainer_callbacks.append(
                TeacherDistillationScheduleCallback(interval=teacher_distill_interval)
            )
        if sample_lr_reference_max_steps is not None:
            if sample_lr_switch_step is None:
                raise ValueError(
                    "sample_lr_switch_step is required when sample-aware LR is enabled"
                )
            trainer_callbacks.append(
                SampleAwareCosineCallback(
                    reference_max_steps=sample_lr_reference_max_steps,
                    switch_step=sample_lr_switch_step,
                    step_scale=sample_lr_step_scale,
                    batch_scale=sample_lr_batch_scale,
                )
            )
        if local_torch_compile:
            trainer_callbacks.append(
                LocalCompileCallback(
                    mode=local_torch_compile_mode,
                    cudagraphs=local_torch_compile_cudagraphs,
                    compile_teacher=local_torch_compile_teacher,
                    scope=local_torch_compile_scope,
                )
            )
        trainer_callbacks.append(RuntimeIntervalCallback())
        if early_stopping_enabled:
            if not posthoc_threshold_sweep_enabled:
                raise ValueError(
                    "early_stopping_enabled=True requires posthoc_threshold_sweep_enabled=True"
                )
            trainer_callbacks.append(
                EarlyStoppingCallback(
                    target_acc=early_stopping_target_acc,
                    patience=early_stopping_patience,
                    threshold_min=early_stopping_threshold_min,
                    threshold_max=early_stopping_threshold_max,
                    threshold_steps=early_stopping_threshold_steps,
                )
            )
        trainer_callbacks.append(DetailedLossesCallback())
        trainer_callbacks.append(ModelStatsCallback())

        collate_fn = data_pipeline.get_collate_fn()
        base_metrics_fn = data_pipeline.get_metrics_fn(model)

        total_layers = model.total_layers
        exit_layers = sorted(int(layer) for layer in model.position_exits.keys())
        model._posthoc_sweep_metrics_enabled = bool(posthoc_threshold_sweep_enabled)
        compute_metrics = partial(
            compute_metrics_with_exit,
            total_layers=total_layers,
            exit_layers=exit_layers,
            target_acc=early_stopping_target_acc,
            threshold_min=early_stopping_threshold_min,
            threshold_max=early_stopping_threshold_max,
            threshold_steps=early_stopping_threshold_steps,
            patience=int(getattr(model, "mcqueen_patience", 1)),
            base_metrics_fn=base_metrics_fn,
        )

        trainer_type = trainer_cls or HighwayTrainer
        extra_trainer_kwargs = dict(trainer_kwargs or {})
        trainer = trainer_type(
            model=model,
            args=training_args,
            train_dataset=dataset.get("train"),
            eval_dataset=dataset.get("validation"),
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            processing_class=data_pipeline.image_processor,
            data_collator=collate_fn,
            callbacks=trainer_callbacks,
            **extra_trainer_kwargs,
        )

        trainer.tokenizer = getattr(trainer, "tokenizer", None) or data_pipeline.image_processor

        return trainer

    @staticmethod
    def setup_bops(trainer: HighwayTrainer, w_bits: int = 32, a_bits: int = 32, data_args=None):
        """
        Configure BOPs computation for the trainer.

        All necessary information is extracted from the trainer's model automatically.

        Args:
            trainer: The HighwayTrainer instance (model must implement HighwayModelInterface)
            w_bits: Weight bits
            a_bits: Activation bits
            data_args: Optional DataTrainingArguments for image size override
        """
        from .bops import create_bops_config_from_model

        image_size_override = getattr(data_args, "image_crop_size", None) if data_args else None

        trainer.bops_config = create_bops_config_from_model(
            trainer.model,
            w_bits=w_bits,
            a_bits=a_bits,
            image_size_override=image_size_override,
        )
