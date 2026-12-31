from __future__ import annotations

from collections.abc import Mapping

from loguru import logger
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandAugment,
    RandomHorizontalFlip,
    RandomErasing,
    RandomResizedCrop,
    Resize,
    ToTensor,
)
from torchvision.transforms.functional import InterpolationMode


def get_transforms(
    image_processor,
    is_train=True,
    *,
    resize_size_override: int | None = None,
    crop_size_override: int | None = None,
    randaugment_num_ops: int = 0,
    randaugment_magnitude: int = 9,
    random_erasing_prob: float = 0.0,
):
    if not hasattr(image_processor, "size"):
        raise ValueError(
            f"image_processor ({type(image_processor).__name__}) must have a 'size' attribute for classification transforms."
        )

    def _size_field(val, key: str):
        if isinstance(val, Mapping):
            return val.get(key)
        if hasattr(val, key):
            return getattr(val, key)
        try:
            return val[key]
        except Exception:
            return None

    def _to_hw(val) -> tuple[int, int]:
        if val is None:
            raise ValueError("Cannot derive (H, W) from None")
        if isinstance(val, int):
            return (int(val), int(val))
        if isinstance(val, (list, tuple)):
            if len(val) != 2:
                raise ValueError(f"Expected 2-tuple size, got {val}")
            return (int(val[0]), int(val[1]))
        shortest_edge = _size_field(val, "shortest_edge")
        if shortest_edge is not None:
            se = int(shortest_edge)
            return (se, se)
        height = _size_field(val, "height")
        width = _size_field(val, "width")
        if height is not None and width is not None:
            return (int(height), int(width))
        raise ValueError(f"Unsupported size format: {val}")

    if resize_size_override is not None:
        resize_size = (int(resize_size_override), int(resize_size_override))
    else:
        resize_size = _to_hw(getattr(image_processor, "size", None))

    if crop_size_override is not None:
        crop_size = (int(crop_size_override), int(crop_size_override))
    else:
        crop_size_attr = getattr(image_processor, "crop_size", None)
        crop_size = _to_hw(crop_size_attr) if crop_size_attr is not None else resize_size

    if resize_size[0] <= 0 or resize_size[1] <= 0:
        raise ValueError(f"Invalid classification resize_size derived from image_processor.size: {resize_size}")
    if crop_size[0] <= 0 or crop_size[1] <= 0:
        raise ValueError(f"Invalid classification crop_size derived from image_processor.crop_size: {crop_size}")

    crop_size_attr = getattr(image_processor, "crop_size", None)
    logger.info(
        f"[ClassificationTransforms] Using resize_size={resize_size} crop_size={crop_size} "
        f"from size={getattr(image_processor, 'size', None)} crop_size={crop_size_attr} "
        f"(processor={type(image_processor).__name__})"
    )
    normalize = Normalize(mean=image_processor.image_mean, std=image_processor.image_std)
    # Processors store PIL resampling constants (bicubic = 3).
    resample = int(getattr(image_processor, "resample", 2))
    interpolation = {
        0: InterpolationMode.NEAREST,
        2: InterpolationMode.BILINEAR,
        3: InterpolationMode.BICUBIC,
    }.get(resample, InterpolationMode.BILINEAR)

    if is_train:
        transforms = [
            RandomResizedCrop(crop_size, interpolation=interpolation),
            RandomHorizontalFlip(),
        ]
        if randaugment_num_ops > 0:
            transforms.append(
                RandAugment(
                    num_ops=int(randaugment_num_ops),
                    magnitude=int(randaugment_magnitude),
                )
            )
        transforms.extend([ToTensor(), normalize])
        if random_erasing_prob > 0:
            transforms.append(RandomErasing(p=float(random_erasing_prob)))
        return Compose(transforms)
    else:
        # An integer resize preserves the aspect ratio.
        eval_resize_size = resize_size[0] if resize_size[0] == resize_size[1] else resize_size
        return Compose(
            [
                Resize(eval_resize_size, interpolation=interpolation),
                CenterCrop(crop_size),
                ToTensor(),
                normalize,
            ]
        )


def transforms_warpper(func):
    def warpped_transforms(example_batch):
        if "pixel_values" in example_batch:
            return example_batch

        images = [func(image.convert("RGB")) for image in example_batch["images"]]

        labels = None
        if "labels" in example_batch:
            labels = example_batch["labels"]
        elif "label" in example_batch:
            labels = example_batch["label"]

        out = {"pixel_values": images}
        if labels is not None:
            out["labels"] = labels
        return out

    return warpped_transforms
