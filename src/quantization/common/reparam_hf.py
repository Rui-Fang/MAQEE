import torch
from loguru import logger
from torch.nn.parameter import Parameter


def _set_quantizer_params_per_tensor(q, delta: torch.Tensor, zero_point: torch.Tensor):
    """Set quantizer params to per-tensor (scalar) delta/zero_point.

    Handles both Parameter-based (upstream ERQ) and buffer-based (MAQEE) quantizers.
    """
    if delta.numel() != 1 or zero_point.numel() != 1:
        raise ValueError(
            f"Expected scalar delta/zero_point for per-tensor quantization, got {delta.shape} and {zero_point.shape}"
        )

    # Shared storage across modules prevents safetensors serialization.
    delta = delta.detach().clone().contiguous()
    zero_point = zero_point.detach().clone().contiguous()

    cur_delta = getattr(q, "delta", None)
    cur_zero = getattr(q, "zero_point", None)

    if cur_delta is None or isinstance(cur_delta, Parameter) or cur_zero is None or isinstance(cur_zero, Parameter):
        q.delta = Parameter(delta)
        q.zero_point = Parameter(zero_point)
        if hasattr(q, "inv_delta"):
            q.inv_delta = (1.0 / q.delta).detach().clone().contiguous()
        return

    delta = delta.to(device=cur_delta.device, dtype=cur_delta.dtype).detach().clone().contiguous()
    zero_point = zero_point.to(device=cur_zero.device, dtype=cur_zero.dtype).detach().clone().contiguous()

    if not isinstance(cur_delta, torch.Tensor) or not isinstance(cur_zero, torch.Tensor):
        raise TypeError("Quantizer delta/zero_point must be torch.Tensor or torch.nn.Parameter")

    if cur_delta.shape != delta.shape or cur_delta.dtype != delta.dtype or cur_delta.device != delta.device:
        try:
            delattr(q, "delta")
        except AttributeError as exc:
            raise RuntimeError("Failed to delete existing 'delta' before re-registering buffer") from exc
        q.register_buffer("delta", delta, persistent=True)
    else:
        q.delta.copy_(delta)

    if cur_zero.shape != zero_point.shape or cur_zero.dtype != zero_point.dtype or cur_zero.device != zero_point.device:
        try:
            delattr(q, "zero_point")
        except AttributeError as exc:
            raise RuntimeError("Failed to delete existing 'zero_point' before re-registering buffer") from exc
        q.register_buffer("zero_point", zero_point, persistent=True)
    else:
        q.zero_point.copy_(zero_point)

    if hasattr(q, "inv_delta"):
        inv = torch.where(q.delta == 0, q.delta.new_tensor(1e-10), 1.0 / q.delta)
        inv = inv.detach().clone().contiguous()
        cur_inv = getattr(q, "inv_delta")
        if (
            isinstance(cur_inv, torch.Tensor)
            and cur_inv.shape == inv.shape
            and cur_inv.dtype == inv.dtype
            and cur_inv.device == inv.device
        ):
            cur_inv.copy_(inv)
        else:
            try:
                delattr(q, "inv_delta")
            except AttributeError:
                pass
            q.register_buffer("inv_delta", inv, persistent=True)

    # Mark the folded scales as calibrated so the next forward pass keeps them.
    if hasattr(q, "inited"):
        q.inited.fill_(1)
    if hasattr(q, "_python_inited"):
        q._python_inited = True


def _compute_reparam_params(input_quantizer) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """
    Compute the reparameterization parameters (r, b, target_delta, target_zero_point)
    from a calibrated input quantizer.

    Returns None if the quantizer is not calibrated.
    """
    if input_quantizer.delta is None:
        return None

    is_calibrated = False
    if hasattr(input_quantizer, "_python_inited") and input_quantizer._python_inited:
        is_calibrated = True
    elif hasattr(input_quantizer, "inited") and input_quantizer.inited.item() != 0:
        is_calibrated = True

    if not is_calibrated:
        return None

    act_delta = input_quantizer.delta.reshape(-1)
    act_zero_point = input_quantizer.zero_point.reshape(-1)
    act_min = -act_zero_point * act_delta

    target_delta = torch.mean(act_delta)
    target_zero_point = torch.mean(act_zero_point)
    target_min = -target_zero_point * target_delta

    r = act_delta / target_delta
    b = act_min / r - target_min

    return r, b, target_delta, target_zero_point


def _apply_reparam_to_linear(
    linear_module: torch.nn.Module,
    r: torch.Tensor,
    b: torch.Tensor,
    target_delta: torch.Tensor,
    target_zero_point: torch.Tensor,
):
    """
    Apply reparameterization to a Linear layer using pre-computed (r, b).
    Updates the Linear weight, bias, and input_quantizer.
    """
    device = linear_module.weight.device
    r = r.to(device)
    b = b.to(device)

    # Broadcast scalar scales across input channels before folding.
    in_features = int(linear_module.weight.data.shape[1])
    r_vec = r.reshape(-1)
    b_vec = b.reshape(-1)
    if r_vec.numel() == 1:
        r_vec = r_vec.expand(in_features)
    if b_vec.numel() == 1:
        b_vec = b_vec.expand(in_features)
    if r_vec.numel() != in_features or b_vec.numel() != in_features:
        raise ValueError(
            "Reparam expects r/b to match Linear.in_features. "
            f"Got r.numel={int(r_vec.numel())}, b.numel={int(b_vec.numel())}, in_features={in_features}."
        )

    # Fold into the Linear layer's weight: W' = W * r
    linear_module.weight.data.mul_(r_vec.view(1, -1))

    # Fold bias correction: bias' = bias + W' @ b
    bias_correction = torch.mv(linear_module.weight.data, b_vec)
    if linear_module.bias is not None:
        linear_module.bias.data.add_(bias_correction)
    else:
        linear_module.bias = Parameter(bias_correction)

    linear_module.input_quantizer.channel_wise = False
    _set_quantizer_params_per_tensor(
        linear_module.input_quantizer,
        target_delta.reshape(1).contiguous(),
        target_zero_point.reshape(1).contiguous(),
    )

    if hasattr(linear_module.weight_quantizer, "inited"):
        linear_module.weight_quantizer.inited.fill_(0)
    if hasattr(linear_module.weight_quantizer, "_python_inited"):
        linear_module.weight_quantizer._python_inited = False


def _fold_layernorm_shared(
    ln_module: torch.nn.LayerNorm,
    linear_modules: list[torch.nn.Module],
):
    """
    Fold LayerNorm into multiple Linear layers that SHARE the same LayerNorm input.

    For HuggingFace ViT/DeiT where Q, K, V share layernorm_before:
    - Compute reparam params from the FIRST linear's quantizer
    - Apply the SAME (r, b) to ALL linear layers
    - Modify LayerNorm only ONCE

    This ensures mathematical correctness when multiple layers share an input.
    """
    if not linear_modules:
        return

    ref_linear = None
    reparam_params = None
    for linear in linear_modules:
        if not hasattr(linear, "input_quantizer"):
            continue
        params = _compute_reparam_params(linear.input_quantizer)
        if params is not None:
            ref_linear = linear
            reparam_params = params
            break

    if reparam_params is None:
        logger.warning("No calibrated quantizer found among shared linear layers; skipping reparam.")
        return

    r, b, target_delta, target_zero_point = reparam_params
    device = ln_module.weight.device
    r = r.to(device)
    b = b.to(device)

    logger.debug(
        f"[Reparam] Using reference quantizer from {type(ref_linear).__name__}, "
        f"r.shape={r.shape}, b.shape={b.shape}, target_delta={target_delta.item():.6f}"
    )

    # Apply the same affine change to all projections sharing this LayerNorm.
    ln_module.weight.data.div_(r)
    ln_module.bias.data.div_(r).sub_(b)

    for linear in linear_modules:
        if not hasattr(linear, "input_quantizer"):
            logger.warning(f"Skipping {type(linear).__name__} - no input_quantizer")
            continue
        _apply_reparam_to_linear(linear, r, b, target_delta, target_zero_point)

    for linear in linear_modules:
        if hasattr(linear, "input_quantizer"):
            linear._share_qkv_input_quant = True


def _fold_layernorm_single(
    ln_module: torch.nn.LayerNorm,
    linear_module: torch.nn.Module,
):
    """
    Fold LayerNorm into a single Linear layer (e.g., layernorm_after -> intermediate.dense).
    """
    if not hasattr(linear_module, "input_quantizer"):
        logger.warning(f"Skipping folding for {type(linear_module).__name__} as input_quantizer is not present.")
        return

    reparam_params = _compute_reparam_params(linear_module.input_quantizer)
    if reparam_params is None:
        logger.warning(f"Skipping folding for {type(linear_module).__name__} as input_quantizer is not calibrated.")
        return

    r, b, target_delta, target_zero_point = reparam_params
    device = ln_module.weight.device
    r = r.to(device)
    b = b.to(device)

    ln_module.weight.data.div_(r)
    ln_module.bias.data.div_(r).sub_(b)

    _apply_reparam_to_linear(linear_module, r, b, target_delta, target_zero_point)


@torch.no_grad()
def layernorm_scale_reparameterization_hf(q_model, model_name: str):
    """
    Scale reparameterization adapted for Hugging Face DeiT/ViT/Swin structure.

    For shared LayerNorm (e.g., layernorm_before shared by Q, K, V):
    - Compute reparam parameters (r, b) from the FIRST calibrated quantizer
    - Apply the SAME (r, b) to ALL layers sharing that LayerNorm
    - This ensures mathematical correctness

    The transformation is:
        x_new = x / r - b
        LN.weight' = LN.weight / r
        LN.bias' = LN.bias / r - b
        Linear.weight' = Linear.weight * r
        Linear.bias' = Linear.bias + Linear.weight' @ b
    """
    from models.common import ArchType, HighwayModelInterface

    root_module = q_model.main_model

    if isinstance(q_model, HighwayModelInterface):
        arch = q_model.arch_type
    else:
        name = model_name.lower()
        if "swin" in name:
            arch = ArchType.SWIN
        else:
            arch = ArchType.DEIT

    if arch in (ArchType.DEIT, ArchType.VIT):
        logger.info("Starting scale reparameterization for HF DeiT/ViT model...")
        for i, layer_module in enumerate(root_module.encoder.layer):
            ln_before = layer_module.layernorm_before
            attention_block = layer_module.attention.attention
            qkv_modules = [attention_block.query, attention_block.key, attention_block.value]

            logger.debug(f"Reparam: Processing encoder layer {i}, layernorm_before (shared by Q,K,V).")
            _fold_layernorm_shared(ln_before, qkv_modules)

            ln_after = layer_module.layernorm_after
            intermediate_dense = layer_module.intermediate.dense

            logger.debug(f"Reparam: Processing encoder layer {i}, layernorm_after.")
            _fold_layernorm_single(ln_after, intermediate_dense)

    elif arch == ArchType.SWIN:
        logger.info("Starting scale reparameterization for HF Swin model...")
        for i, layer_module in enumerate(root_module.encoder.layers):
            for j, block_module in enumerate(layer_module.blocks):
                ln_before = block_module.layernorm_before
                attention_block = block_module.attention
                qkv_modules = [attention_block.q_proj, attention_block.k_proj, attention_block.v_proj]

                logger.debug(f"Reparam: Processing encoder layer {i} block {j}, layernorm_before (shared by Q,K,V).")
                _fold_layernorm_shared(ln_before, qkv_modules)

                ln_after = block_module.layernorm_after
                intermediate_dense = block_module.mlp.fc1

                logger.debug(f"Reparam: Processing encoder layer {i} block {j}, layernorm_after.")
                _fold_layernorm_single(ln_after, intermediate_dense)
    else:
        logger.warning(f"Unsupported architecture type {arch} for reparameterization.")

    logger.info("Completed scale reparameterization for HF model.")
    return q_model
