from loguru import logger


def get_nearest_value_index(arr, target):
    return min(range(len(arr)), key=lambda i: abs(arr[i] - target))


def get_main_model(model):
    """
    Get the main backbone module from a model.

    This helper is used to reduce model-structure hardcoding across the codebase.
    It performs two tasks:
    1) Unwrap common wrappers (e.g., torch.compile OptimizedModule, DDP/DataParallel)
    2) Return the actual backbone module for both:
       - Highway models: `model.main_model`
       - HF image classification models: `model.vit` / `model.deit` / `model.swin`

    Args:
        model: HighwayModelInterface, HF PreTrainedModel, or a wrapped module.

    Returns:
        Backbone module (e.g., ViTModel/DeiTModel/SwinModel, or highway main_model).
    """

    from models.common import HighwayModelInterface

    seen = set()

    def _unwrap(obj):
        while obj is not None and id(obj) not in seen:
            seen.add(id(obj))
            for attr in ("_orig_mod", "module"):
                candidate = getattr(obj, attr, None)
                if candidate is None or candidate is obj:
                    continue
                obj = candidate
                break
            else:
                return obj
        return obj

    backbone = _unwrap(model)

    if isinstance(backbone, HighwayModelInterface):
        return backbone.main_model

    if hasattr(backbone, "main_model"):
        return getattr(backbone, "main_model")

    for name in ("vit", "deit", "swin"):
        sub = getattr(backbone, name, None)
        if sub is not None:
            return sub

    base_model = getattr(backbone, "base_model", None)
    if base_model is not None:
        return base_model

    raise TypeError(
        "Unsupported model structure for get_main_model. "
        f"Got {type(model).__name__}. "
        "Expected HighwayModelInterface or HF models exposing one of: 'vit', 'deit', 'swin', or 'base_model'."
    )


def get_encoder_layers_for_hooks(model):
    """Return encoder layers for forward hooks.

    This helper is intentionally *not* tied to HighwayModelInterface.
    It supports:
    - Highway models (unwrap via model.main_model)
    - HF ViT/DeiT classification models (model.vit.encoder.layer / model.deit.encoder.layer)
    - HF Swin models (model.swin.encoder.layers)

    If the structure is not recognized, it raises TypeError with guidance.
    """

    backbone = get_main_model(model)

    # Bare backbones (HF ViT/DeiT <= 5.13): encoder.layer
    encoder = getattr(backbone, "encoder", None)
    if encoder is not None and getattr(encoder, "layer", None) is not None:
        return encoder.layer

    # HF ViT >= 5.14 stores blocks directly on the backbone.
    direct_layers = getattr(backbone, "layers", None)
    if direct_layers is not None:
        return direct_layers

    # Bare backbones (HF Swin): encoder.layers (stages)
    if encoder is not None and getattr(encoder, "layers", None) is not None:
        return encoder.layers

    for name in ("vit", "deit"):
        sub = getattr(backbone, name, None)
        if sub is not None and getattr(getattr(sub, "encoder", None), "layer", None) is not None:
            return sub.encoder.layer
        if sub is not None and getattr(sub, "layers", None) is not None:
            return sub.layers
    swin = getattr(backbone, "swin", None)
    if swin is not None and getattr(getattr(swin, "encoder", None), "layers", None) is not None:
        return swin.encoder.layers

    raise TypeError(
        "Unsupported teacher/student model structure for activation hooks. "
        f"Got {type(model).__name__}. "
        "Expected HighwayModelInterface, or HF models exposing one of: "
        "`vit.encoder.layer`, `deit.encoder.layer`, `vit.layers`, `deit.layers`, "
        "`encoder.layer`, `swin.encoder.layers`, `encoder.layers`, or `layers`."
    )


def get_encoder_blocks(model):
    """Return a flat list of Transformer *blocks*.

    For ViT/DeiT-style models this is typically `encoder.layer`.
    For Swin this flattens `encoder.layers` (stages) into their `stage.blocks`.

    This function is the canonical way to get per-block modules for MPQ/SQNR.
    """

    layers = list(get_encoder_layers_for_hooks(model))
    if not layers:
        return []

    if hasattr(layers[0], "blocks"):
        blocks = []
        for stage in layers:
            stage_blocks = getattr(stage, "blocks", None)
            if stage_blocks is None:
                raise TypeError(f"Expected Swin stage to have 'blocks', got {type(stage).__name__}.")
            blocks.extend(list(stage_blocks))
        return blocks

    return layers


def normalize_block_bitwidths(bops_config, bitwidths):
    """Normalize bitwidth spec into per-block list[int].

    Canonical MPQ representation is *one bitwidth per block*.
    Accepted inputs:
    - int
    - list[int] length 1 (broadcast)
    - list[int] length == num_blocks (per-block)
    - Swin only: list[int] length == len(depths) (per-stage), expanded via depths
    """

    if bitwidths is None:
        raise ValueError("bitwidths must not be None")

    num_blocks = int(getattr(bops_config, "num_hidden_layers"))
    if num_blocks <= 0:
        raise ValueError(f"Invalid num_hidden_layers={num_blocks} for {type(bops_config).__name__}")

    if isinstance(bitwidths, (int, float)):
        return [int(bitwidths)] * num_blocks

    if isinstance(bitwidths, str):
        bitwidths = [int(b) for b in bitwidths.split(",") if b.strip()]

    bw = list(bitwidths)
    if len(bw) == 0:
        raise ValueError("bitwidths must be non-empty")
    if len(bw) == 1:
        return [int(bw[0])] * num_blocks
    if len(bw) == num_blocks:
        return [int(b) for b in bw]

    depths = getattr(bops_config, "depths", None)
    if depths is not None and len(bw) == len(depths):
        expanded = []
        for stage_bit, depth in zip(bw, depths):
            expanded.extend([int(stage_bit)] * int(depth))
        if len(expanded) != num_blocks:
            raise ValueError(
                "Expanded per-stage bitwidths do not match num_blocks: "
                f"expanded={len(expanded)} num_blocks={num_blocks} depths={list(depths)}"
            )
        logger.warning(f"Got per-stage bitwidths (len={len(bw)}); expanded to per-block (len={num_blocks}) for MPQ.")
        return expanded

    raise ValueError(
        "Unsupported bitwidths length for MPQ. "
        f"Got len={len(bw)}. Expected 1 or {num_blocks} "
        + (f"or per-stage len={len(depths)} for Swin." if depths is not None else ".")
    )
