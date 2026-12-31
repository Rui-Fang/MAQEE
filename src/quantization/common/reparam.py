import torch
from torch.nn.parameter import Parameter
from loguru import logger


@torch.no_grad()
def layernorm_scale_reparameterization(q_model, model_name: str):
    """
    Scale reparameterization adapted for DeiT structure:
    - Fold LayerNorm scale/shift into the following linear (qkv or mlp dense).
    - Force following module's input quantizer to per-tensor (channel_wise=False) and
      collapse delta/zero_point to scalars (mean), then mark weight quantizer as not inited.
    """
    module_dict = {}
    if "deit" in model_name:
        model_encoder_layers = q_model.deit.encoder.layer
    else:
        root = getattr(q_model, "deit", None) or getattr(q_model, "encoder", None) or q_model
        model_encoder_layers = getattr(root, "encoder", root)

    for name, module in model_encoder_layers.named_modules():
        module_dict[name] = module
        idx = name.rfind(".")
        if idx == -1:
            idx = 0
        father_name = name[:idx]
        if father_name in module_dict:
            father_module = module_dict[father_name]
        else:
            continue

        if "layernorm_before" in name or "layernorm_after" in name:
            if "layernorm_before" in name:
                next_module = father_module.attention.attention.qkv
            elif "layernorm_after" in name:
                next_module = father_module.intermediate.dense
            else:
                continue

            act_delta = next_module.input_quantizer.delta.reshape(-1)
            act_zero_point = next_module.input_quantizer.zero_point.reshape(-1)
            act_delta = act_delta.to(module.weight.data.device)
            act_zero_point = act_zero_point.to(module.weight.data.device)
            act_min = -act_zero_point * act_delta

            target_delta = torch.mean(act_delta)
            target_zero_point = torch.mean(act_zero_point)
            target_min = -target_zero_point * target_delta

            r = act_delta / target_delta
            b = act_min / r - target_min

            module.weight.data = module.weight.data / r
            module.bias.data = module.bias.data / r - b

            next_module.weight.data = next_module.weight.data * r
            if next_module.bias is not None:
                next_module.bias.data = next_module.bias.data + torch.mm(
                    next_module.weight.data, b.reshape(-1, 1)
                ).reshape(-1)
            else:
                next_module.bias = Parameter(torch.Tensor(next_module.out_features))
                next_module.bias.data = torch.mm(next_module.weight.data, b.reshape(-1, 1)).reshape(-1)

            next_module.input_quantizer.channel_wise = False
            next_module.input_quantizer.delta = Parameter(target_delta).contiguous()
            next_module.input_quantizer.zero_point = Parameter(target_zero_point).contiguous()
            if hasattr(next_module.weight_quantizer, "inited"):
                try:
                    next_module.weight_quantizer.inited.fill_(0)
                except Exception:
                    next_module.weight_quantizer.inited = torch.zeros_like(next_module.weight_quantizer.inited)

    logger.debug("complete scale reparameterization")
    return q_model
