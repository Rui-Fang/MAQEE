from types import SimpleNamespace

import torch
from PIL import Image
from torchvision.transforms import RandAugment, RandomErasing, RandomResizedCrop, Resize
from torchvision.transforms.functional import InterpolationMode

from data.transforms import get_transforms
from models.common.highway_mixin import HighwayClassificationMixin
from models.common.highway_outputs import ExitOutput


def test_imagenet_training_augmentations_are_configurable():
    processor = SimpleNamespace(
        size={"height": 224, "width": 224},
        crop_size={"height": 224, "width": 224},
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
        resample=3,
    )
    transform = get_transforms(
        processor,
        is_train=True,
        randaugment_num_ops=2,
        randaugment_magnitude=9,
        random_erasing_prob=0.1,
    )

    assert any(isinstance(op, RandAugment) for op in transform.transforms)
    assert any(isinstance(op, RandomErasing) for op in transform.transforms)
    crop = next(op for op in transform.transforms if isinstance(op, RandomResizedCrop))
    assert crop.interpolation == InterpolationMode.BICUBIC
    output = transform(Image.new("RGB", (256, 256), color=(127, 127, 127)))
    assert output.shape == (3, 224, 224)


def test_augreg_validation_resize_preserves_aspect_ratio_and_uses_bicubic():
    processor = SimpleNamespace(
        size={"shortest_edge": 248},
        crop_size={"height": 224, "width": 224},
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
        resample=3,
    )
    transform = get_transforms(processor, is_train=False)
    resize = next(op for op in transform.transforms if isinstance(op, Resize))

    assert resize.size == 248
    assert resize.interpolation == InterpolationMode.BICUBIC
    assert transform(Image.new("RGB", (400, 300))).shape == (3, 224, 224)


def test_highway_loss_is_normalized_by_exit_weight_sum():
    model = SimpleNamespace(
        config=SimpleNamespace(
            label_smoothing=0.0,
            highway_distill_coeff=0.0,
            backbone_distill_coeff=0.0,
            highway_loss_coeff=1.0,
            train_strategy="normal",
        ),
        num_labels=2,
        highway_weights=torch.tensor([1.0, 1.0, 1.0, 1.0]),
        exit_threshold=[1.0, 1.0, 1.0, 1.0],
        step=torch.tensor(0),
        training=True,
    )
    labels = torch.tensor([0, 1])
    logits = torch.zeros(2, 2)
    exits = ExitOutput(
        all_highway_logits=tuple(torch.zeros(2, 2) for _ in range(4)),
        all_scores=tuple(torch.zeros(2) for _ in range(4)),
    )

    loss, losses = HighwayClassificationMixin.compute_loss(model, labels, logits, exits)

    expected = torch.log(torch.tensor(2.0))
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(losses["highway_cel_loss"], expected)


def _distillation_loss(*, teacher_logits, distill_scale, loss_scale=1.0):
    model = SimpleNamespace(
        config=SimpleNamespace(
            label_smoothing=0.0,
            highway_distill_coeff=0.8,
            backbone_distill_coeff=0.8,
            distill_loss_scale=loss_scale,
            highway_loss_coeff=0.3,
            train_strategy="normal",
        ),
        teacher_model=object(),
        _teacher_distill_scale=distill_scale,
        num_labels=2,
        highway_weights=torch.tensor([1.0]),
        exit_threshold=[1.0],
        step=torch.tensor(0),
        training=True,
    )
    labels = torch.tensor([0, 1])
    logits = torch.tensor([[2.0, -1.0], [-1.0, 2.0]])
    exits = ExitOutput(
        all_highway_logits=(torch.tensor([[1.5, -0.5], [-0.5, 1.5]]),),
        all_scores=(torch.zeros(2),),
    )
    return HighwayClassificationMixin.compute_loss(
        model,
        labels,
        logits,
        exits,
        teacher_logits=teacher_logits,
    )[0]


def test_sparse_teacher_distillation_preserves_20_80_expected_mix():
    teacher_logits = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])

    # With interval=2, one step has no teacher and the other receives 2x KL.
    sparse_mean = (
        _distillation_loss(teacher_logits=None, distill_scale=0.0)
        + _distillation_loss(teacher_logits=teacher_logits, distill_scale=2.0)
    ) / 2
    every_step = _distillation_loss(teacher_logits=teacher_logits, distill_scale=1.0)

    torch.testing.assert_close(sparse_mean, every_step)


def test_configured_distillation_loss_scale_doubles_kl_contribution():
    teacher_logits = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
    no_teacher = _distillation_loss(teacher_logits=None, distill_scale=0.0)
    regular = _distillation_loss(teacher_logits=teacher_logits, distill_scale=1.0)
    doubled = _distillation_loss(
        teacher_logits=teacher_logits,
        distill_scale=1.0,
        loss_scale=2.0,
    )

    torch.testing.assert_close(doubled - no_teacher, 2.0 * (regular - no_teacher))
