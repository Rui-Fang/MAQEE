import math
import types
from typing import Optional

import torch
import torch.nn.functional as F
from loguru import logger
from torch import nn

from .base_quant_modules import BaseQuantModule, MatMul


def set_quant_state(model, input_quant=False, weight_quant=False):
    for _, m in model.named_modules():
        if isinstance(m, (BaseQuantModule)):
            m.set_quant_state(input_quant, weight_quant)


def qkv_projections(module):
    names = ("q_proj", "k_proj", "v_proj") if hasattr(module, "q_proj") else ("query", "key", "value")
    return tuple(getattr(module, name, None) for name in names)


def _project_qkv(self, hidden_states: torch.Tensor):
    """Project Q/K/V, sharing fake activation quantization when possible."""
    route_a_qkv = getattr(self, "_route_a_qkv", None)
    if route_a_qkv is not None:
        return route_a_qkv(hidden_states)

    query, key, value = qkv_projections(self)
    shared_quantizer = getattr(query, "input_quantizer", None)
    explicitly_shared = all(
        bool(getattr(projection, "_share_qkv_input_quant", False)) for projection in (query, key, value)
    )
    can_share = (
        shared_quantizer is not None
        and (
            explicitly_shared
            or (
                getattr(key, "input_quantizer", None) is shared_quantizer
                and getattr(value, "input_quantizer", None) is shared_quantizer
            )
        )
        and bool(getattr(query, "use_input_quant", False))
        and bool(getattr(key, "use_input_quant", False))
        and bool(getattr(value, "use_input_quant", False))
        and hasattr(query, "forward_quantized_input")
        and hasattr(key, "forward_quantized_input")
        and hasattr(value, "forward_quantized_input")
    )
    if can_share:
        # Q/K/V keep separate but numerically identical qparam buffers so
        # save_pretrained does not mistake them for undeclared tied weights.
        quantized_hidden_states = shared_quantizer(hidden_states)
        fused_weight = getattr(self, "_cached_qkv_weight", None)
        fused_splits = getattr(self, "_cached_qkv_splits", None)
        can_fuse = (
            torch.is_tensor(fused_weight)
            and fused_splits is not None
            and all(bool(getattr(projection, "fast_infer_enabled", False)) for projection in (query, key, value))
        )
        if can_fuse:
            fused = F.linear(
                quantized_hidden_states,
                fused_weight,
                getattr(self, "_cached_qkv_bias", None),
            )
            return torch.split(fused, fused_splits, dim=-1)
        train_cache_enabled = all(
            bool(getattr(projection, "train_weight_cache_enabled", False))
            and hasattr(projection, "quantized_weight_for_forward")
            for projection in (query, key, value)
        )
        if train_cache_enabled:
            # Each cached value is reattached to its FP parameter through ERQ's
            # identity STE, then one concatenated GEMM produces Q/K/V. Autograd
            # splits the fused weight gradient back to the three parameters.
            weights = tuple(
                projection.quantized_weight_for_forward()
                for projection in (query, key, value)
            )
            biases = tuple(projection.bias for projection in (query, key, value))
            if all(bias is None for bias in biases):
                fused_bias = None
            elif all(torch.is_tensor(bias) for bias in biases):
                fused_bias = torch.cat(biases, dim=0)
            else:
                fused_bias = None
                train_cache_enabled = False
            if train_cache_enabled:
                fused = F.linear(
                    quantized_hidden_states,
                    torch.cat(weights, dim=0),
                    fused_bias,
                )
                return torch.split(
                    fused,
                    tuple(int(weight.shape[0]) for weight in weights),
                    dim=-1,
                )
        return (
            query.forward_quantized_input(quantized_hidden_states),
            key.forward_quantized_input(quantized_hidden_states),
            value.forward_quantized_input(quantized_hidden_states),
        )
    return query(hidden_states), key(hidden_states), value(hidden_states)


def patch_swin_self_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.FloatTensor] = None,
    head_mask: Optional[torch.FloatTensor] = None,
    output_attentions: Optional[bool] = False,
) -> tuple[torch.Tensor]:
    batch_size, dim, num_channels = hidden_states.shape
    head_dim = self.head_dim if hasattr(self, "q_proj") else self.attention_head_size
    hidden_shape = (batch_size, dim, -1, head_dim)

    query, key, value = _project_qkv(self, hidden_states)
    query_layer = query.view(hidden_shape).transpose(1, 2)
    key_layer = key.view(hidden_shape).transpose(1, 2)
    value_layer = value.view(hidden_shape).transpose(1, 2)

    # Apply scaling before MatMul to stabilize activation quantization.
    query_layer = query_layer / math.sqrt(head_dim)

    attention_scores = self.matmul1(query_layer, key_layer.transpose(-1, -2))

    if hasattr(self, "q_proj"):
        attention_scores = attention_scores + self.relative_position_bias()
    else:
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        relative_position_bias = relative_position_bias.view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )

        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attention_scores = attention_scores + relative_position_bias.unsqueeze(0)

    if attention_mask is not None:
        mask_shape = attention_mask.shape[0]
        attention_scores = attention_scores.view(
            batch_size // mask_shape, mask_shape, self.num_attention_heads, dim, dim
        )
        attention_scores = attention_scores + attention_mask.unsqueeze(1).unsqueeze(0)
        attention_scores = attention_scores.view(-1, self.num_attention_heads, dim, dim)

    attention_probs = nn.functional.softmax(attention_scores, dim=-1)

    if hasattr(self, "q_proj"):
        attention_probs = F.dropout(attention_probs, p=self.attention_dropout, training=self.training)
    else:
        attention_probs = self.dropout(attention_probs)

    if head_mask is not None:
        attention_probs = attention_probs * head_mask

    context_layer = self.matmul2(attention_probs, value_layer)
    context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
    new_context_layer_shape = context_layer.size()[:-2] + (num_channels,)
    context_layer = context_layer.view(new_context_layer_shape)

    if hasattr(self, "q_proj"):
        return self.o_proj(context_layer), attention_probs
    outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)

    return outputs


def patch_vit_self_attention_forward(self, hidden_states, head_mask=None, output_attentions=False):
    """Expose both attention matrix products to the quantizer."""
    batch_size, seq_len, _ = hidden_states.shape
    new_shape = (batch_size, seq_len, self.num_attention_heads, self.attention_head_size)

    query, key, value = _project_qkv(self, hidden_states)
    query_layer = query.view(*new_shape).transpose(1, 2)
    key_layer = key.view(*new_shape).transpose(1, 2)
    value_layer = value.view(*new_shape).transpose(1, 2)

    attention_scores = self.matmul1(query_layer, key_layer.transpose(-1, -2))

    attention_scores = attention_scores * self.scaling
    attention_probs = nn.functional.softmax(attention_scores, dim=-1)
    attention_probs = nn.functional.dropout(attention_probs, p=self.dropout_prob, training=self.training)

    if head_mask is not None:
        attention_probs = attention_probs * head_mask

    context_layer = self.matmul2(attention_probs, value_layer)

    context_layer = context_layer.transpose(1, 2).contiguous()
    new_context_layer_shape = (batch_size, seq_len, self.all_head_size)
    context_layer = context_layer.reshape(new_context_layer_shape)

    return context_layer, attention_probs


def prepare_hf_for_quantization(model):
    """Install quantizable attention products in ViT, DeiT and Swin."""
    attention_patch_map = {
        "DeiTSelfAttention": patch_vit_self_attention_forward,
        "ViTSelfAttention": patch_vit_self_attention_forward,
        "SwinSelfAttention": patch_swin_self_attention_forward,
        "SwinAttention": patch_swin_self_attention_forward,
    }

    for name, module in model.named_modules():
        patch_fn = attention_patch_map.get(module.__class__.__name__)
        if patch_fn is not None:
            for idx in (1, 2):
                matmul_attr = f"matmul{idx}"
                if not hasattr(module, matmul_attr):
                    module.add_module(matmul_attr, MatMul())
                    logger.debug(f"Added {matmul_attr} to {name}")
            if not hasattr(module, "_is_patched"):
                module.forward = types.MethodType(patch_fn, module)
                module._is_patched = True

    logger.info("Finished preparing HF-style DeiT/Swin model for quantization.")
    return model
