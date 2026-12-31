import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import HighwayMatMul


class SwinLinearHighway(nn.Module):
    def __init__(self, config, stage: int) -> None:
        super(SwinLinearHighway, self).__init__()
        self.num_features = int(config.embed_dim * 2**stage)
        self.layernorm = nn.LayerNorm(self.num_features, eps=config.layer_norm_eps)
        self.pooler = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(self.num_features, config.num_labels) if config.num_labels > 0 else nn.Identity()

    def forward(self, encoder_outputs):
        sequence_output = encoder_outputs
        sequence_output = self.layernorm(sequence_output)
        pooled_output = self.pooler(sequence_output.transpose(1, 2))
        pooled_output = torch.flatten(pooled_output, 1)
        logits = self.classifier(pooled_output)
        return logits, pooled_output


class ConvCore(nn.Module):
    def __init__(self, features, use_proj=True, layernorm=True):
        super().__init__()
        self.use_proj = use_proj
        self.conv1 = nn.Sequential(
            nn.Conv2d(features, features, 1, 1, 0, bias=True),
            nn.GELU(),
            nn.BatchNorm2d(features, eps=1e-5),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(features, features, 1, 1, 0, bias=True),
            nn.BatchNorm2d(features, eps=1e-5),
        )
        if use_proj:
            self.proj = nn.Conv2d(features, features, 3, 1, 1, groups=features)
            self.proj_act = nn.GELU()
            self.proj_bn = nn.BatchNorm2d(features, eps=1e-5)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x0 = x
        x = x.permute(0, 2, 1).reshape(B, C, H, W)
        x = self.conv1(x)
        if self.use_proj:
            x = self.proj(x)
            x = self.proj_act(x)
            x = self.proj_bn(x)
        x = self.conv2(x)
        x = x.flatten(2).permute(0, 2, 1) + x0
        return x


class GlobalSparseAttnCore(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0, sr_ratio=1):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.scale = qk_scale or head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr = sr_ratio
        if self.sr > 1:
            self.sampler = nn.AvgPool2d(1, sr_ratio)
        else:
            self.sampler = nn.Identity()
            self.upsample = nn.Identity()
            self.norm = nn.Identity()

        self.matmul1 = HighwayMatMul()
        self.matmul2 = HighwayMatMul()

    def forward(self, x, H: int, W: int):
        B, N, C = x.shape
        if self.sr > 1.0:
            x = x.transpose(1, 2).reshape(B, C, H, W)
            x = self.sampler(x)
            x = x.flatten(2).transpose(1, 2)

        qkv = self.qkv(x).reshape(B, -1, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = self.matmul1(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = self.matmul2(attn, v).transpose(1, 2).reshape(B, -1, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinHighwayModule(nn.Module):
    def __init__(self, config, stage: int, layernorm=True) -> None:
        super(SwinHighwayModule, self).__init__()
        self.num_features = int(config.embed_dim * 2**stage)
        self.layernorm = nn.LayerNorm(self.num_features, eps=config.layer_norm_eps) if layernorm else nn.Identity()
        self.core = None
        self.classifier = SwinLinearHighway(config, stage)

    def forward(self, encoder_outputs):
        hidden_states = encoder_outputs
        hidden_states = self.layernorm(hidden_states)

        B, N, C = hidden_states.shape
        H = W = int(math.sqrt(N))
        assert H * W == N, "Input feature has wrong size"

        core_output = self.core(hidden_states, H, W)
        logits, pooled_output = self.classifier(core_output)

        return logits, pooled_output


class SwinConvHighway(SwinHighwayModule):
    def __init__(self, config, stage: int, layernorm=True, use_proj=True) -> None:
        super(SwinConvHighway, self).__init__(config, layernorm=layernorm, stage=stage)
        self.core = ConvCore(self.num_features, use_proj=use_proj, layernorm=layernorm)


class SwinAttnHighway(SwinHighwayModule):
    def __init__(self, config, stage: int, layernorm, sr_ratio) -> None:
        super(SwinAttnHighway, self).__init__(config, layernorm=layernorm, stage=stage)
        self.core = GlobalSparseAttnCore(dim=self.num_features, sr_ratio=sr_ratio)
