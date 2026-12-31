from __future__ import annotations


SUPPORTED_QUANTIZERS = {
    "erq": "erq",
    "repq": "repq",
}


def normalize_quantizer_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in SUPPORTED_QUANTIZERS:
        supported = ", ".join(sorted(SUPPORTED_QUANTIZERS))
        raise ValueError(f"Unsupported quantization approach: {name!r}. Supported approaches: {supported}.")
    return SUPPORTED_QUANTIZERS[key]


def get_quantizer_class(name: str):
    from quantization import get_q_manager

    return get_q_manager(normalize_quantizer_name(name))
