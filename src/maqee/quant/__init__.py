from .registry import SUPPORTED_QUANTIZERS, get_quantizer_class, normalize_quantizer_name

__all__ = [
    "LayerBank",
    "SUPPORTED_QUANTIZERS",
    "apply_layer_bank",
    "disable_fast_infer",
    "enable_fast_infer",
    "get_quantizer_class",
    "layernorm_scale_reparameterization_hf",
    "normalize_quantizer_name",
    "set_quant_state",
]


def __getattr__(name: str):
    if name in {"disable_fast_infer", "enable_fast_infer"}:
        from . import fast_infer

        return getattr(fast_infer, name)
    if name in {"LayerBank", "apply_layer_bank"}:
        from . import layer_bank

        return getattr(layer_bank, name)
    if name in {"layernorm_scale_reparameterization_hf", "set_quant_state"}:
        from . import state

        return getattr(state, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
