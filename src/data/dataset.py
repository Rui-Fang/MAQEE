from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image
from datasets import Image as DatasetImage
from datasets import load_dataset
from loguru import logger
from PIL import PngImagePlugin

# Some ImageNet PNGs contain ICC profiles larger than the default 1 MiB limit.
PNG_METADATA_CHUNK_LIMIT = 16 * 1024 * 1024
PngImagePlugin.MAX_TEXT_CHUNK = max(PngImagePlugin.MAX_TEXT_CHUNK, PNG_METADATA_CHUNK_LIMIT)


def pil_loader(path: str):
    with open(path, "rb") as f:
        im = Image.open(f)
        return im.convert("RGB")


def prepare_dataset(data_args, model_args, training_args=None):
    dataset_name = data_args.dataset_name
    load_kwargs: Dict[str, Any] = {}
    if data_args.dataset_config_name:
        load_kwargs["name"] = data_args.dataset_config_name
    if getattr(data_args, "streaming", False):
        load_kwargs["streaming"] = True

    local_dataset_path = getattr(data_args, "local_dataset_path", None)
    dataset_path = Path(local_dataset_path).expanduser() if local_dataset_path else None
    if dataset_path is not None:
        if not dataset_path.is_dir():
            raise ValueError(f"Local dataset path does not exist or is not a directory: {dataset_path}")
        parquet_dir = dataset_path / "data"
        data_files = {
            split: [str(path) for path in sorted(parquet_dir.glob(f"{prefix}-*.parquet"))]
            for split, prefix in (
                ("train", "train"),
                ("validation", "validation"),
                ("test", "test"),
            )
        }
        data_files = {split: files for split, files in data_files.items() if files}
        if not data_files:
            raise ValueError(f"No Parquet dataset shards found under {parquet_dir}")
        logger.info(
            "Loading local Parquet dataset from {} (splits={})",
            dataset_path,
            {split: len(files) for split, files in data_files.items()},
        )
        dataset = load_dataset("parquet", data_files=data_files, **load_kwargs)
    else:
        dataset = load_dataset(dataset_name, **load_kwargs)

    if "validation" not in dataset:
        if "valid" in dataset:
            dataset["validation"] = dataset["valid"]
        elif "test" in dataset:
            dataset["validation"] = dataset["test"]

    if "validation" not in dataset.keys():
        assert isinstance(data_args.train_val_split, float) and data_args.train_val_split > 0.0, (
            "train_val_split should be a float between 0 and 1"
        )
        split = dataset["train"].train_test_split(data_args.train_val_split)
        dataset["train"] = split["train"]
        dataset["validation"] = split["test"]

    if getattr(data_args, "streaming", False) and "train" in dataset:
        shuffle_buffer_size = 64 if local_dataset_path else 10_000
        dataset["train"] = dataset["train"].shuffle(
            seed=training_args.seed if training_args else 42,
            buffer_size=shuffle_buffer_size,
        )

    threshold_calibration_samples = int(getattr(data_args, "threshold_calibration_samples", 0) or 0)
    calibration_from_validation_remainder = bool(
        getattr(data_args, "threshold_calibration_from_validation_remainder", False)
    )
    validation_already_partitioned = False
    if threshold_calibration_samples > 0:
        if calibration_from_validation_remainder:
            max_eval_samples = getattr(data_args, "max_eval_samples", None)
            if max_eval_samples is None or int(max_eval_samples) <= 0:
                raise ValueError(
                    "threshold_calibration_from_validation_remainder=True requires max_eval_samples > 0"
                )
            if "validation" not in dataset:
                raise ValueError(
                    "threshold_calibration_from_validation_remainder=True requires a validation split"
                )
            validation = dataset["validation"]
            if not hasattr(validation, "select"):
                raise TypeError(
                    "Validation-remainder threshold calibration requires a non-streaming dataset with select()."
                )
            eval_samples = int(max_eval_samples)
            required_samples = eval_samples + threshold_calibration_samples
            if required_samples > len(validation):
                raise ValueError(
                    "max_eval_samples + threshold_calibration_samples exceeds the validation split "
                    f"({eval_samples} + {threshold_calibration_samples} > {len(validation)})"
                )
            shuffled = validation.shuffle(seed=training_args.seed if training_args else 42)
            dataset["validation"] = shuffled.select(range(eval_samples))
            dataset["threshold_calibration"] = shuffled.select(range(eval_samples, required_samples))
            validation_already_partitioned = True
            logger.info(
                "Partitioned shuffled validation into {} final-eval and {} disjoint threshold-calibration samples.",
                eval_samples,
                threshold_calibration_samples,
            )
        else:
            if "train" not in dataset:
                raise ValueError("threshold_calibration_samples requires a training split")
            train_split = dataset["train"]
            if hasattr(train_split, "select"):
                if threshold_calibration_samples >= len(train_split):
                    raise ValueError(
                        "threshold_calibration_samples must be smaller than the training split "
                        f"({threshold_calibration_samples} >= {len(train_split)})"
                    )
                shuffled = train_split.shuffle(seed=training_args.seed if training_args else 42)
                dataset["threshold_calibration"] = shuffled.select(range(threshold_calibration_samples))
                dataset["train"] = shuffled.select(range(threshold_calibration_samples, len(shuffled)))
            elif hasattr(train_split, "take") and hasattr(train_split, "skip"):
                dataset["threshold_calibration"] = train_split.take(threshold_calibration_samples)
                dataset["train"] = train_split.skip(threshold_calibration_samples)
            else:
                raise TypeError(
                    "Training dataset cannot create a disjoint threshold-calibration split "
                    "(requires select or take/skip)."
                )
            logger.info(
                "Reserved {} disjoint training samples for threshold calibration.",
                threshold_calibration_samples,
            )

    if data_args.max_train_samples is not None and "train" in dataset:
        if hasattr(dataset["train"], "select"):
            dataset["train"] = dataset["train"].select(range(data_args.max_train_samples))
        else:
            dataset["train"] = dataset["train"].take(int(data_args.max_train_samples))
    if data_args.max_eval_samples is not None and "validation" in dataset and not validation_already_partitioned:
        validation = dataset["validation"].shuffle(seed=training_args.seed if training_args else None)
        dataset["validation"] = (
            validation.select(range(data_args.max_eval_samples))
            if hasattr(validation, "select")
            else validation.take(int(data_args.max_eval_samples))
        )

    dataset_name_lower = dataset_name.lower()

    for subdataset in dataset.keys():
        if "cifar" in dataset_name_lower:
            dataset[subdataset] = cifar_formatting(dataset[subdataset])
        elif "imagenet" in dataset_name_lower:
            dataset[subdataset] = imagenet_formatting(dataset[subdataset])
        else:
            raise NotImplementedError(f"Unsupported dataset: {data_args.dataset_name}")

    return dataset


def cifar_formatting(subdataset):
    subdataset = subdataset.rename_column("fine_label", "labels")
    subdataset = subdataset.rename_column("img", "images")
    subdataset = subdataset.cast_column("images", DatasetImage(mode="RGB"))
    return subdataset


def imagenet_formatting(subdataset):
    subdataset = subdataset.rename_column("label", "labels")
    subdataset = subdataset.rename_column("image", "images")
    subdataset = subdataset.cast_column("images", DatasetImage(mode="RGB"))
    return subdataset


def get_label_mapping(dataset, data_args=None, model_args=None):
    train_features = dataset["train"].features if "train" in dataset else {}

    if "label" in train_features:
        labels = list(train_features["label"].names)
    else:
        labels = None
        for feature in train_features.values():
            if hasattr(feature, "names"):
                labels = list(feature.names)
                break

        if labels is None:
            raise KeyError("The dataset does not contain any feature with label information.")

    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    return labels, label2id, id2label


def collate_fn_formatted(examples):
    if not examples:
        raise ValueError("collate_fn_formatted received an empty batch")
    if any("labels" not in ex for ex in examples):
        missing = sum(1 for ex in examples if "labels" not in ex)
        raise KeyError(
            "Classification batch is missing 'labels' ({} / {}). "
            "This usually means the dataset transform dropped labels.".format(missing, len(examples))
        )
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor(np.array([np.array(example["labels"]) for example in examples]))
    return {"pixel_values": pixel_values, "labels": labels}
