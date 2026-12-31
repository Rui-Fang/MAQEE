from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default="facebook/deit-base-distilled-patch16-224",
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"},
    )
    model_type: Optional[str] = field(
        default=None,
        metadata={"help": "If training from scratch, pass a model type from the list"},
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None, metadata={"help": "Cache directory for pretrained models."}
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    image_processor_name: str = field(default=None, metadata={"help": "Name or path of preprocessor config."})
    token: bool = field(
        default=True,
        metadata={"help": "Use the configured Hugging Face Hub token."},
    )
    ignore_mismatched_sizes: bool = field(
        default=False,
        metadata={"help": "Will enable to load a pretrained model whose head dimensions are different."},
    )
    backbone: str = field(default="ViT", metadata={"help": "Backbone architecture (ViT, DeiT or Swin)."})
    teacher_model_ckpt: Optional[str] = field(default=None, metadata={"help": "Path to the teacher model checkpoint"})
    backbone_distill_coeff: float = field(default=0.1)


@dataclass
class BaseHighwayArguments:
    train_highway: bool = field(default=True, metadata={"help": "train highway"})

    threshold: float = field(default=0.8, metadata={"help": "threshold"})

    exit_strategy: str = field(
        default="entropy", metadata={"help": "Exit score (entropy, confidence or confidence_diff)."}
    )

    train_strategy: str = field(
        default="normal", metadata={"help": "Training strategy, for example highway_weighted+backbone."}
    )

    num_early_exits: int = field(default=4, metadata={"help": "number of exits"})

    position_exits: Optional[str] = field(default=None, metadata={"help": "One-based block indices for intermediate exits."})

    highway_type: Optional[str] = field(
        default="linear",
        metadata={"help": "Exit head architecture (linear, lgvit or lgvit_ln)."},
    )
    target_acc: float = field(default=0.87, metadata={"help": "the target accuracy for the model with early exits"})
    early_stopping_enabled: bool = field(
        default=True,
        metadata={"help": "Stop training when post-hoc validation efficiency stops improving."},
    )
    posthoc_threshold_sweep_enabled: bool = field(
        default=True,
        metadata={"help": "Compute the uniform post-hoc threshold sweep during periodic evaluation."},
    )
    early_stopping_patience: int = field(
        default=3,
        metadata={"help": "Validation sweeps without post-hoc metric improvement before stopping."},
    )
    early_stopping_threshold_min: float = field(default=0.6)
    early_stopping_threshold_max: float = field(default=1.0)
    early_stopping_threshold_steps: int = field(default=21)


@dataclass
class HighwayModelArguments(ModelArguments, BaseHighwayArguments):
    highway_loss_coeff: float = field(default=0.3)
    frozen_highway_loss_coeff: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Optional highway-loss coefficient while the backbone is frozen. "
                "The regular highway_loss_coeff is restored when the backbone unfreezes."
            )
        },
    )
    highway_distill_coeff: float = field(default=0.1)
    distill_loss_scale: float = field(
        default=1.0,
        metadata={
            "help": (
                "Additional multiplier applied to both backbone and highway KL "
                "terms. This is independent of sparse-teacher interval scaling."
            )
        },
    )
    homo_coefficient: float = field(default=0.01)
    hete_coefficient: float = field(default=0.01)
    output_hidden_states: bool = field(default=False)
    label_smoothing: float = field(default=0.0)
    freeze_backbone: bool = field(default=False)
    freeze_backbone_keep_layernorm: bool = field(
        default=False,
        metadata={
            "help": "When freeze_backbone=True, keep all nn.LayerNorm parameters trainable (useful for recovery)."
        },
    )
    backbone_freeze_epoch: Optional[int] = field(default=5)
    backbone_freeze_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Optional optimizer step at which to unfreeze; overrides epoch scheduling."},
    )
    backbone_unfreeze_pattern: str = field(
        default=r"highway",
        metadata={"help": "Regex pattern for params to keep trainable when backbone is frozen."},
    )
    attn_soft_range_loss_weight: float = field(default=0.0)
    attn_soft_range_alpha: float = field(default=0.05)
    attn_soft_range_layers: str = field(default="all")
    local_torch_compile: bool = field(
        default=False,
        metadata={"help": "Compile encoder blocks and highway heads individually instead of compiling the whole model."},
    )
    local_torch_compile_mode: str = field(default="default")
    local_torch_compile_cudagraphs: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable TorchInductor CUDA Graphs for locally compiled modules. "
                "Keep disabled for training because evaluation/streaming shape changes "
                "can invalidate CUDA Graph allocator state."
            )
        },
    )
    local_torch_compile_teacher: bool = field(default=True)
    local_torch_compile_scope: str = field(
        default="blocks",
        metadata={"help": "Compile scope: 'blocks' or the complete 'encoder'."},
    )
    trainable_weight_quant_cache: bool = field(
        default=False,
        metadata={
            "help": (
                "Quantize trainable weights once per optimizer step and reuse "
                "the detached values through an identity STE."
            )
        },
    )
    teacher_distill_interval: int = field(
        default=1,
        metadata={
            "help": (
                "Run the teacher every N optimizer steps. Distillation weights "
                "are scaled on active steps to preserve their expected value."
            )
        },
    )
    sample_lr_reference_max_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Reference max_steps used for sample-aware cosine LR remapping."},
    )
    sample_lr_switch_step: Optional[int] = field(
        default=None,
        metadata={"help": "Checkpoint step where the effective batch size changes."},
    )
    sample_lr_step_scale: float = field(
        default=1.0,
        metadata={"help": "Reference optimizer-step equivalents processed by each new step."},
    )
    sample_lr_batch_scale: float = field(
        default=1.0,
        metadata={"help": "Optional linear LR multiplier for the larger effective batch."},
    )
