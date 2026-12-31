from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DataTrainingArguments:
    """Dataset, preprocessing and calibration options."""

    dataset_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "Dataset identifier on the Hugging Face Hub."
        },
    )
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    local_dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Optional local dataset repository containing split Parquet shards under data/."},
    )
    train_dir: Optional[str] = field(default=None, metadata={"help": "A folder containing the training data."})
    validation_dir: Optional[str] = field(default=None, metadata={"help": "A folder containing the validation data."})
    train_val_split: Optional[float] = field(
        default=0.15, metadata={"help": "Percent to split off of train for validation."}
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": "Limit the number of training examples."
        },
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": "Limit the number of evaluation examples."
        },
    )
    image_resize_size: Optional[int] = field(
        default=None,
        metadata={"help": "Override image resize size (shortest edge). If not set, uses image processor default."},
    )
    image_crop_size: Optional[int] = field(
        default=None,
        metadata={"help": "Override image crop size for training/eval. If not set, uses image processor default."},
    )
    streaming: bool = field(
        default=False,
        metadata={"help": "Stream dataset shards instead of materializing the full dataset on local disk."},
    )
    threshold_calibration_samples: int = field(
        default=0,
        metadata={
            "help": (
                "Reserve this many samples from the training split for MPQ threshold calibration. "
                "Reserved samples are removed from training and use evaluation transforms."
            )
        },
    )
    threshold_calibration_from_validation_remainder: bool = field(
        default=False,
        metadata={
            "help": (
                "Take threshold-calibration samples from the shuffled validation examples immediately after "
                "max_eval_samples, keeping calibration and final evaluation disjoint."
            )
        },
    )
    randaugment_num_ops: int = field(
        default=0,
        metadata={"help": "Number of RandAugment operations for training; 0 disables RandAugment."},
    )
    randaugment_magnitude: int = field(default=9)
    random_erasing_prob: float = field(
        default=0.0,
        metadata={"help": "RandomErasing probability for training; 0 disables it."},
    )

    def __post_init__(self):
        if self.dataset_name is None and self.train_dir is None and self.validation_dir is None:
            raise ValueError("Need either a dataset name or a training/validation folder.")
        if self.threshold_calibration_samples < 0:
            raise ValueError("threshold_calibration_samples must be non-negative")
        if self.randaugment_num_ops < 0:
            raise ValueError("randaugment_num_ops must be non-negative")
        if not 0 <= self.randaugment_magnitude <= 30:
            raise ValueError("randaugment_magnitude must be between 0 and 30")
        if not 0.0 <= self.random_erasing_prob <= 1.0:
            raise ValueError("random_erasing_prob must be between 0 and 1")
