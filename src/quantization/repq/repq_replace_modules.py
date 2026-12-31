from copy import deepcopy

import torch.nn as nn
from loguru import logger

from models.common import HighwayMatMul
from quantization.common import MatMul
from quantization.layer_bank import get_module_layer_id

from .repq_modules import QuantConv2d, QuantLinear, QuantMatMul


def _clone_params(source, target):
    target.weight = nn.Parameter(source.weight.data.clone())
    if source.bias is not None:
        target.bias = nn.Parameter(source.bias.data.clone())
    else:
        target.bias = None
    return target


def replace_with_quantized_modules(model, input_quant_params={}, weight_quant_params={}, args=None):
    input_quant_params_embed = deepcopy(input_quant_params)
    input_quant_params_embed["n_bits"] = 8

    input_quant_params_log_quant = deepcopy(input_quant_params)
    input_quant_params_log_quant["log_quant"] = True

    input_quant_params_channel = deepcopy(input_quant_params)
    input_quant_params_channel["channel_wise"] = True

    modules_to_replace = {}
    for name, m in model.named_modules():
        if not list(m.children()):
            if isinstance(m, nn.Conv2d):
                if "embeddings.patch_embeddings.projection" in name:
                    logger.debug(f"Skipping quantization for embedding projection: {name}")
                    continue

                q_conv = QuantConv2d(
                    m.in_channels,
                    m.out_channels,
                    m.kernel_size,
                    m.stride,
                    m.padding,
                    m.dilation,
                    m.groups,
                    m.bias is not None,
                    input_quant_params_embed if "embed" in name else input_quant_params,
                    weight_quant_params,
                )
                modules_to_replace[name] = _clone_params(m, q_conv)

            elif isinstance(m, nn.Linear):
                is_attention_qkv = "qkv" in name
                is_intermediate_layer = "intermediate.dense" in name
                channel_wise = args.reparam and (is_attention_qkv or is_intermediate_layer)
                q_linear = QuantLinear(
                    m.in_features,
                    m.out_features,
                    input_quant_params_channel if channel_wise else input_quant_params,
                    weight_quant_params,
                )
                modules_to_replace[name] = _clone_params(m, q_linear)

            elif isinstance(m, MatMul) or isinstance(m, HighwayMatMul):
                log_quant = args.log_quant_matmal2 and "matmul2" in name
                params = input_quant_params_log_quant if log_quant else input_quant_params
                q_matmul = QuantMatMul(params)
                modules_to_replace[name] = q_matmul

    for name, new_m in modules_to_replace.items():
        parts = name.split(".")
        module_path = parts[:-1]
        module_name = parts[-1]

        current_module = model
        for part in module_path:
            current_module = getattr(current_module, part)

        setattr(current_module, module_name, new_m)

    logger.debug("Finished replacing modules with quantized versions.")
    return model


def replace_with_quant_modules_hf(model, input_quant_params=None, weight_quant_params=None, args=None, mpq_dict=None):
    if weight_quant_params is None:
        weight_quant_params = {}
    if input_quant_params is None:
        input_quant_params = {}

    w_distrb = None
    if mpq_dict and "w_precision_distribution" in mpq_dict:
        w_distrb = mpq_dict["w_precision_distribution"]
        if isinstance(w_distrb, str):
            w_distrb = [int(i) for i in w_distrb.split(",")]

    input_quant_params_embed = deepcopy(input_quant_params)
    input_quant_params_embed["n_bits"] = 8
    input_quant_params_matmul2 = deepcopy(input_quant_params)
    input_quant_params_matmul2["log_quant"] = True
    input_quant_params_channel = deepcopy(input_quant_params)
    input_quant_params_channel["channel_wise"] = True

    modules_to_replace = {}
    for name, m in model.named_modules():
        if list(m.children()):
            continue
        current_weight_params = deepcopy(weight_quant_params)
        current_input_params = deepcopy(input_quant_params)
        layer_number = get_module_layer_id(name, model)
        if w_distrb and layer_number is not None:
            current_weight_params["n_bits"] = w_distrb[layer_number]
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
                q_linear = QuantLinear(m.in_features, m.out_features, input_quant_params_channel, current_weight_params)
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
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            if name.endswith((
                ".attention.query", ".attention.key", ".attention.value", ".intermediate.dense",
                ".attention.q_proj", ".attention.k_proj", ".attention.v_proj", ".mlp.fc1",
            )):
                if hasattr(m, "input_quantizer") and m.input_quantizer.delta is not None:
                    delta = m.input_quantizer.delta.reshape(-1)
                    zero_point = m.input_quantizer.zero_point.reshape(-1)
                    mean_delta = delta.mean()
                    mean_zero_point = zero_point.mean()
                    m.input_quantizer.channel_wise = False
                    m.input_quantizer.delta.data.fill_(mean_delta)
                    m.input_quantizer.zero_point.data.fill_(mean_zero_point)
    logger.info("Finished replacing modules with quantized versions for HF model.")
    return model


def determine_quantization_precision(
    name,
    current_input_params,
    current_weight_params,
    input_precision_distribution,
    weight_precision_distribution,
):
    layer_number = [int(s) for s in name.split(".") if s.isdigit()]
    if len(layer_number) == 1 and "highway" not in name:
        current_input_params["n_bits"] = input_precision_distribution[layer_number[0]]
        current_weight_params["n_bits"] = weight_precision_distribution[layer_number[0]]
    elif len(layer_number) != 1:
        logger.warning(f"Layer number not found in name: {name}. Using default precision.")
        current_input_params["n_bits"] = input_precision_distribution[0]
        current_weight_params["n_bits"] = weight_precision_distribution[0]

    return current_input_params, current_weight_params


def set_quant_state(model, input_quant=False, weight_quant=False):
    for n, m in model.named_modules():
        if isinstance(m, (QuantConv2d, QuantLinear, QuantMatMul)):
            m.set_quant_state(input_quant, weight_quant)
