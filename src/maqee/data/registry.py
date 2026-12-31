from __future__ import annotations


SUPPORTED_DATASETS = {
    "cifar100": "cifar100",
    "cifar-100": "cifar100",
    "uoft-cs/cifar100": "cifar100",
    "imagenet": "imagenet",
    "imagenet1k": "imagenet",
    "imagenet-1k": "imagenet",
    "ilsvrc/imagenet-1k": "imagenet",
}


def normalize_dataset_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in SUPPORTED_DATASETS:
        supported = ", ".join(sorted(set(SUPPORTED_DATASETS.values())))
        raise ValueError(f"Unsupported dataset: {name!r}. Supported datasets: {supported}.")
    return SUPPORTED_DATASETS[key]
