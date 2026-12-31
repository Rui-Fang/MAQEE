from copy import deepcopy

import torch.nn as nn
from loguru import logger

from models.common import HighwayMatMul
from quantization.common import MatMul
from quantization.layer_bank import get_module_layer_id

from .erq_modules import QuantConv2d, QuantLinear, QuantMatMul


def replace_with_quant_modules_hf(model, input_quant_params=None, weight_quant_params=None, args=None, mpq_dict=None):
    """Replace projections and attention products with ERQ modules."""
    if weight_quant_params is None:
        weight_quant_params = {}
    if input_quant_params is None:
        input_quant_params = {}

    w_distrb = None
    if mpq_dict and "w_precision_distribution" in mpq_dict:
        w_distrb = mpq_dict["w_precision_distribution"]
        w_distrb = [int(i) for i in w_distrb.split(",")] if isinstance(w_distrb, str) else w_distrb

    a_distrb = None
    if mpq_dict and "a_precision_distribution" in mpq_dict:
        a_distrb = mpq_dict["a_precision_distribution"]
        a_distrb = [int(i) for i in a_distrb.split(",")] if isinstance(a_distrb, str) else a_distrb

    modules_to_replace = {}
    for name, m in model.named_modules():
        if list(m.children()):
            continue

        current_weight_params = deepcopy(weight_quant_params)
        current_input_params = deepcopy(input_quant_params)

        layer_number = get_module_layer_id(name, model)
        if layer_number is not None:
            if w_distrb:
                current_weight_params["n_bits"] = w_distrb[layer_number]
            if a_distrb:
                current_input_params["n_bits"] = a_distrb[layer_number]

        input_quant_params_embed = deepcopy(current_input_params)
        input_quant_params_embed["n_bits"] = 8
        input_quant_params_matmul2 = deepcopy(current_input_params)
        input_quant_params_matmul2["log_quant"] = True
        input_quant_params_channel = deepcopy(current_input_params)
        input_quant_params_channel["channel_wise"] = True

        if isinstance(m, nn.Conv2d):
            if "embeddings.patch_embeddings.projection" in name:
                logger.debug(f"Skipping quantization for embedding projection: {name}")
                continue
            if "embed" in name:
                q_conv = QuantConv2d(
                    m.in_channels,
                    m.out_channels,
                    m.kernel_size,
                    m.stride,
                    m.padding,
                    m.dilation,
                    m.groups,
                    m.bias is not None,
                    input_quant_params_embed,
                    current_weight_params,
                )
            else:
                q_conv = QuantConv2d(
                    m.in_channels,
                    m.out_channels,
                    m.kernel_size,
                    m.stride,
                    m.padding,
                    m.dilation,
                    m.groups,
                    m.bias is not None,
                    current_input_params,
                    current_weight_params,
                )
            q_conv.weight.data.copy_(m.weight.data)
            if m.bias is not None:
                q_conv.bias.data.copy_(m.bias.data)
            else:
                q_conv.bias = None
            modules_to_replace[name] = q_conv

        elif isinstance(m, nn.Linear):
            if name.endswith((
                ".attention.query", ".attention.key", ".attention.value", ".intermediate.dense",
                ".attention.q_proj", ".attention.k_proj", ".attention.v_proj", ".mlp.fc1",
            )):
                current_weight_params["two_part"] = True
                q_linear = QuantLinear(m.in_features, m.out_features, input_quant_params_channel, current_weight_params)
                current_weight_params.pop("two_part")
            else:
                q_linear = QuantLinear(m.in_features, m.out_features, current_input_params, current_weight_params)
            q_linear.weight.data.copy_(m.weight.data)
            if m.bias is not None:
                q_linear.bias.data.copy_(m.bias.data)
            else:
                q_linear.bias = None
            modules_to_replace[name] = q_linear

        elif isinstance(m, (MatMul, HighwayMatMul)):
            if "matmul2" in name:
                q_matmul = QuantMatMul(input_quant_params_matmul2)
            else:
                q_matmul = QuantMatMul(current_input_params)
            modules_to_replace[name] = q_matmul

    for name, new_m in modules_to_replace.items():
        parts = name.split(".")
        parent_name = ".".join(parts[:-1])
        child_name = parts[-1]
        try:
            parent_module = model.get_submodule(parent_name)
            setattr(parent_module, child_name, new_m)
        except AttributeError:
            if parent_name == "":
                setattr(model, child_name, new_m)
            else:
                logger.error(f"Could not find parent module {parent_name} to replace {child_name}")
    logger.info("Finished replacing modules with quantized versions for HF model.")

    # QKV and MLP inputs switch to per-tensor scales only after LayerNorm folding.
    return model
