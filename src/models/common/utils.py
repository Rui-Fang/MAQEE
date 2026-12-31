import math

import torch
import torch.nn as nn


class HighwayMatMul(nn.Module):
    """
    Matmul placeholder for quantization replacement.
    """

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, y)


class AdaptiveDownSampling(nn.Module):
    """Adaptive downsampling for feature alignment"""

    def __init__(self, output_size):
        super().__init__()
        self.sampler = nn.AdaptiveAvgPool2d(output_size=output_size)

    def forward(self, x):
        batch_size, num_patches, channels = x.shape
        height = width = int(math.sqrt(num_patches))
        x = x.transpose(1, 2).reshape(batch_size, channels, height, width)
        x = self.sampler(x)
        x = x.flatten(2).transpose(1, 2)
        return x


def maybe_cast_tensor_dtype(x: torch.Tensor, expected_dtype: torch.dtype) -> torch.Tensor:
    """Cast tensor to expected dtype if needed.

    This is used to align input dtype with patch-embedding weight dtype for compiled / mixed precision runs.
    """
    if x.dtype != expected_dtype:
        return x.to(expected_dtype)
    return x


def prepare_head_mask(model: nn.Module, head_mask: torch.Tensor | None, num_hidden_layers: int):
    """Prepare attention head masks across Transformers versions."""
    if hasattr(model, "get_head_mask"):
        return model.get_head_mask(head_mask, num_hidden_layers)
    if head_mask is None:
        return None
    if head_mask.dim() == 1:
        head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
    elif head_mask.dim() == 2:
        head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
    return head_mask.to(dtype=next(model.parameters()).dtype)
