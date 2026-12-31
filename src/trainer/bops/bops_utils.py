from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Dict, List, Union

from loguru import logger

from .bops_deit_mixin import BOPsDeiTConfig, BopsDeiTMixin
from .bops_swin_mixin import BOPsSwinConfig, BopsSwinMixin

if TYPE_CHECKING:
    from models.common import HighwayModelInterface


def _unwrap_highway_model(model):
    """
    Return the underlying HighwayModelInterface instance, unwrapping common wrappers
    like torch.compile (OptimizedModule) or DDP/DataParallel.
    """
    from models.common import HighwayModelInterface

    seen = set()

    def _inner(obj):
        if obj is None or id(obj) in seen:
            return None
        if isinstance(obj, HighwayModelInterface):
            return obj
        seen.add(id(obj))
        for attr in ("_orig_mod", "module"):
            candidate = getattr(obj, attr, None)
            if candidate is obj:
                continue
            resolved = _inner(candidate)
            if resolved is not None:
                return resolved
        return None

    resolved = _inner(model)
    if resolved is not None and resolved is not model:
        logger.debug(f"Unwrapped model for BOPs: {type(model).__name__} -> {type(resolved).__name__}")
    return resolved


def create_bops_config_from_model(
    model: "HighwayModelInterface",
    w_bits: Union[int, List[int]] = 32,
    a_bits: Union[int, List[int]] = 32,
    image_processor: Any | None = None,
    image_size_override: int | None = None,
) -> Union[BOPsDeiTConfig, BOPsSwinConfig]:
    """
    Create BOPs configuration directly from a HighwayModelInterface model.

    This is the recommended way to create BOPs config - all necessary
    information is extracted from the model automatically.

    Args:
        model: HighwayModelInterface instance
        w_bits: Weight bits (int or list for MPQ)
        a_bits: Activation bits (int or list for MPQ)
        image_processor: Optional image processor for inferring image size
        image_size_override: Override image size (highest priority). Use this value
            directly if provided, otherwise fallback to image_processor inference.

    Returns:
        BOPsDeiTConfig or BOPsSwinConfig instance

    Raises:
        TypeError: If model does not implement HighwayModelInterface
        AttributeError: If required model attributes are missing

    Example:
        >>> bops_config = create_bops_config_from_model(model, w_bits=4, a_bits=4)
    """
    from models.common import HighwayModelInterface

    model = _unwrap_highway_model(model) or model
    if not isinstance(model, HighwayModelInterface):
        raise TypeError(f"Model must implement HighwayModelInterface, got {type(model).__name__}")

    exit_head_configs = _build_exit_head_configs_from_model(
        model=model,
        w_bits=w_bits if not isinstance(w_bits, list) else w_bits[0],
        a_bits=a_bits if not isinstance(a_bits, list) else a_bits[0],
    )

    mt = model.bops_model_type
    encoder_config = model.encoder_config

    arch_type_str = str(getattr(getattr(model, "arch_type", None), "value", "") or "").lower()
    main_model = getattr(model, "main_model", None)
    has_pooler = bool(getattr(main_model, "pooler", None) is not None)

    resolved_image_size = image_size_override
    if resolved_image_size is None and image_processor is not None:
        resolved_image_size = _infer_square_image_size_from_processor(image_processor)

    if mt == "swin":
        return _create_swin_bops_config(
            encoder_config=encoder_config,
            w_bits=w_bits,
            a_bits=a_bits,
            exit_head_configs=exit_head_configs,
            image_size_override=resolved_image_size,
        )

    return _create_deit_bops_config(
        encoder_config=encoder_config,
        w_bits=w_bits,
        a_bits=a_bits,
        exit_head_configs=exit_head_configs,
        image_size_override=resolved_image_size,
        arch_type=arch_type_str,
        has_pooler=has_pooler,
    )


def _infer_square_image_size_from_processor(image_processor: Any) -> int:
    """Infer square classification crop size from an image processor.

    Prefers `crop_size` when present (typical: resize=256, crop=224). Falls back to `size`.
    Fails fast for non-square sizes, because current BOPs formulas assume square inputs.
    """

    def _to_hw(val) -> tuple[int, int]:
        if val is None:
            raise ValueError("Cannot infer image size from None")
        if isinstance(val, int):
            return (int(val), int(val))
        if isinstance(val, (list, tuple)):
            if len(val) != 2:
                raise ValueError(f"Expected 2-tuple size, got {val}")
            return (int(val[0]), int(val[1]))
        def _field(key: str):
            if isinstance(val, Mapping):
                return val.get(key)
            if hasattr(val, key):
                return getattr(val, key)
            try:
                return val[key]
            except (KeyError, TypeError):
                return None

        shortest_edge = _field("shortest_edge")
        if shortest_edge is not None:
            se = int(shortest_edge)
            return (se, se)
        height = _field("height")
        width = _field("width")
        if height is not None and width is not None:
            return (int(height), int(width))
        raise ValueError(f"Unsupported size format: {val}")

    crop_size = getattr(image_processor, "crop_size", None)
    size = getattr(image_processor, "size", None)
    hw = _to_hw(crop_size) if crop_size is not None else _to_hw(size)
    h, w = hw
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid processor-derived size: {hw}")
    if h != w:
        raise ValueError(
            f"Non-square processor-derived size is not supported by current BOPs formulas: {hw}. "
            "Please use square crop/resize."
        )
    return int(h)


def _build_exit_head_configs_from_model(
    model: "HighwayModelInterface",
    w_bits: int,
    a_bits: int,
) -> List[Dict]:
    """
    Build exit head configurations directly from model's position_exits and highway_type.

    Args:
        model: HighwayModelInterface instance
        w_bits: Weight bits for exit heads
        a_bits: Activation bits for exit heads

    Returns:
        List of exit head config dicts
    """
    position_exits = model.position_exits
    if not position_exits:
        raise ValueError(f"Model {type(model).__name__} has no position_exits defined.")

    highway_type = model.highway_type.lower()
    is_lgvit = "lgvit" in highway_type

    lgvit_types = ["conv_v1", "conv_v2", "sparse_attn_s2", "sparse_attn_s3"]

    exit_head_configs = []
    sorted_positions = sorted(position_exits.keys())

    for idx, layer_pos in enumerate(sorted_positions):
        if is_lgvit:
            if idx < len(lgvit_types):
                head_type = lgvit_types[idx]
            else:
                head_type = lgvit_types[-1]
        else:
            head_type = "linear"

        exit_head_configs.append(
            {
                "transformer_layer_1_based": layer_pos,
                "type": head_type,
                "bits": (w_bits, a_bits),
            }
        )

    return exit_head_configs


def _create_deit_bops_config(
    encoder_config,
    w_bits: Union[int, List[int]] = 32,
    a_bits: Union[int, List[int]] = 32,
    exit_head_configs: List[Dict] | None = None,
    image_size_override: int | None = None,
    arch_type: str = "",
    has_pooler: bool = False,
) -> BOPsDeiTConfig:
    if exit_head_configs is None:
        raise ValueError("exit_head_configs must be provided.")

    if isinstance(w_bits, list):
        if not isinstance(a_bits, list):
            a_bits = [a_bits] * len(w_bits)
        transformer_layer_bits_val = [(w_b, a_b) for w_b, a_b in zip(w_bits, a_bits, strict=True)]
    else:
        transformer_layer_bits_val = [(w_bits, a_bits)] * encoder_config.num_hidden_layers

    intermediate_size = getattr(encoder_config, "intermediate_size", None)
    if intermediate_size is None:
        mlp_ratio = getattr(encoder_config, "mlp_ratio", None)
        hidden_size = getattr(encoder_config, "hidden_size", None)
        if mlp_ratio is None or hidden_size is None:
            raise AttributeError(
                f"encoder_config ({type(encoder_config).__name__}) must have 'intermediate_size' "
                f"or both 'hidden_size' and 'mlp_ratio'."
            )
        intermediate_size = int(round(float(hidden_size) * float(mlp_ratio)))
        logger.info(
            f"Derived intermediate_size={intermediate_size} from hidden_size={hidden_size} and mlp_ratio={mlp_ratio} "
            f"for encoder_config ({type(encoder_config).__name__})."
        )

    config_model_type = str(getattr(encoder_config, "model_type", "") or "").lower()

    inferred_arch = arch_type or config_model_type

    if inferred_arch == "vit" or ("vit" in inferred_arch and "deit" not in inferred_arch):
        num_special_tokens = 1
        has_distillation_head = False
    else:
        num_special_tokens = 2
        has_distillation_head = True

    image_size = int(image_size_override) if image_size_override is not None else int(encoder_config.image_size)

    return BOPsDeiTConfig(
        hidden_size=encoder_config.hidden_size,
        num_hidden_layers=encoder_config.num_hidden_layers,
        num_attention_heads=encoder_config.num_attention_heads,
        intermediate_size=intermediate_size,
        image_size=image_size,
        patch_size=encoder_config.patch_size,
        num_channels=encoder_config.num_channels,
        num_classes=encoder_config.num_labels,
        num_special_tokens=num_special_tokens,
        has_pooler=bool(has_pooler),
        has_distillation_head=bool(has_distillation_head),
        embedding_bits=(32, 32),
        transformer_layer_bits=transformer_layer_bits_val,
        final_classifier_bits=(
            w_bits if not isinstance(w_bits, list) else w_bits[-1],
            a_bits if not isinstance(a_bits, list) else a_bits[-1],
        ),
        exit_head_configs=exit_head_configs,
    )


def _create_swin_bops_config(
    encoder_config,
    w_bits: Union[int, List[int]] = 32,
    a_bits: Union[int, List[int]] = 32,
    exit_head_configs: List[Dict] | None = None,
    image_size_override: int | None = None,
) -> BOPsSwinConfig:
    if exit_head_configs is None:
        raise ValueError("exit_head_configs must be provided.")

    depths = list(encoder_config.depths)
    total_blocks = sum(depths)
    if total_blocks <= 0:
        raise ValueError(f"Invalid Swin depths: {depths}")

    if isinstance(w_bits, list):
        if not isinstance(a_bits, list):
            a_bits = [a_bits] * len(w_bits)
        stage_layer_bits_val = [(w_b, a_b) for w_b, a_b in zip(w_bits, a_bits, strict=True)]
    else:
        stage_layer_bits_val = [(w_bits, a_bits)] * total_blocks

    patch_merging = getattr(encoder_config, "patch_merging", None)
    if patch_merging is None:
        patch_merging = True
        logger.warning(
            f"encoder_config ({type(encoder_config).__name__}) has no 'patch_merging'; defaulting to True for BOPs."
        )

    image_size = int(image_size_override) if image_size_override is not None else int(encoder_config.image_size)

    return BOPsSwinConfig(
        image_size=image_size,
        patch_size=encoder_config.patch_size,
        num_channels=encoder_config.num_channels,
        num_classes=encoder_config.num_labels,
        embed_dim=encoder_config.embed_dim,
        depths=depths,
        num_heads=list(encoder_config.num_heads),
        window_size=encoder_config.window_size,
        mlp_ratio=encoder_config.mlp_ratio,
        qkv_bias=encoder_config.qkv_bias,
        patch_merging=patch_merging,
        embedding_bits=(32, 32),
        stage_layer_bits=stage_layer_bits_val,
        final_classifier_bits=(
            w_bits if not isinstance(w_bits, list) else w_bits[-1],
            a_bits if not isinstance(a_bits, list) else a_bits[-1],
        ),
        exit_head_configs=exit_head_configs,
    )


def compute_bops(model, model_config, eval_exit_counts, is_early_exit_model=True):
    """
    Compute BOPs for a model.

    Args:
        model: HighwayModelInterface instance.
        model_config: BOPs configuration (BOPsDeiTConfig or BOPsSwinConfig).
        eval_exit_counts: Dict mapping exit indices to counts.
        is_early_exit_model: bool, whether the model has early exits.

    Returns:
        Dict with total_bops, avg_bops_per_sample.
    """
    from models.common import HighwayModelInterface

    model = _unwrap_highway_model(model) or model
    if not isinstance(model, HighwayModelInterface):
        raise TypeError(f"Model must implement HighwayModelInterface, got {type(model).__name__}")

    mt = model.bops_model_type
    if mt == "swin":
        return BopsSwinMixin().compute_bops(model_config, eval_exit_counts, is_early_exit_model)

    return BopsDeiTMixin().compute_bops(model_config, eval_exit_counts, is_early_exit_model)
