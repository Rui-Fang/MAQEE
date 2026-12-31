from typing import Callable, Optional

from datasets import DatasetDict
from loguru import logger

from .dataset import prepare_dataset, get_label_mapping, collate_fn_formatted
from .transforms import get_transforms, transforms_warpper


class DataPipeline:
    def __init__(self, data_args, model_args, training_args=None):
        self.data_args = data_args
        self.model_args = model_args
        self.training_args = training_args

        self.dataset: Optional[DatasetDict] = None
        self.image_processor = None
        self.labels = None
        self.label2id = None
        self.id2label = None

        self._dataset_name = data_args.dataset_name.lower()

    def prepare(self, image_processor_class=None) -> DatasetDict:
        logger.info(f"Preparing dataset {self.data_args.dataset_name}...")

        self.dataset = prepare_dataset(self.data_args, self.model_args, self.training_args)
        self.labels, self.label2id, self.id2label = get_label_mapping(self.dataset, self.data_args, self.model_args)

        self._init_image_processor(image_processor_class)
        self._apply_transforms()

        return self.dataset

    def _init_image_processor(self, image_processor_class=None):
        if image_processor_class is None:
            from models.factory import ModelFactory

            self.image_processor = ModelFactory.build_image_processor(self.model_args)
            return

        self.image_processor = image_processor_class.from_pretrained(
            self.model_args.image_processor_name or self.model_args.model_name_or_path,
            cache_dir=self.model_args.cache_dir,
            revision=self.model_args.model_revision,
            trust_remote_code=getattr(self.model_args, "trust_remote_code", False),
            use_fast=True,
        )

    def _apply_transforms(self):
        resize_override = getattr(self.data_args, "image_resize_size", None)
        crop_override = getattr(self.data_args, "image_crop_size", None)
        train_transforms = get_transforms(
            self.image_processor,
            is_train=True,
            resize_size_override=resize_override,
            crop_size_override=crop_override,
            randaugment_num_ops=int(getattr(self.data_args, "randaugment_num_ops", 0) or 0),
            randaugment_magnitude=int(getattr(self.data_args, "randaugment_magnitude", 9)),
            random_erasing_prob=float(getattr(self.data_args, "random_erasing_prob", 0.0)),
        )
        val_transforms = get_transforms(
            self.image_processor,
            is_train=False,
            resize_size_override=resize_override,
            crop_size_override=crop_override,
        )

        for split_name, split_data in self.dataset.items():
            if split_name == "train":
                transform_fn = train_transforms
            else:
                transform_fn = val_transforms
            wrapped = transforms_warpper(transform_fn)
            if hasattr(split_data, "set_transform"):
                split_data.set_transform(wrapped)
            else:
                self.dataset[split_name] = split_data.map(wrapped, batched=True, batch_size=64)

    def get_collate_fn(self) -> Callable:
        return collate_fn_formatted

    def get_metrics_fn(self, model=None) -> Callable:
        from utils.metrics import acc_metrics

        return acc_metrics

    def get_labels_meta(self) -> dict:
        return {
            "num_labels": len(self.labels) if self.labels else 0,
            "label2id": self.label2id,
            "id2label": self.id2label,
        }
