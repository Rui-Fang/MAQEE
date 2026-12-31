from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from safetensors.torch import load_file

from models.vit_highway.configuration_highway_vit import ViTHighwayConfig
from models.vit_highway.modeling_highway_vit import ViTHighwayForImageClassification
from quantization.common import enable_fast_infer, prepare_hf_for_quantization, set_quant_state
from quantization.erq.erq_quantization_manager import ErqQuantizationManager
from quantization.erq.erq_replace_modules import replace_with_quant_modules_hf

from .route_a import prepare_route_a_model


def load_route_a_vit(
    stage_dir: str | Path,
    artifact: str | Path,
    *,
    logical_bits: str | Iterable[int],
    device: str | torch.device = "cuda",
    policy: str = "hybrid-all-linears",
    thresholds: float | Iterable[float] | None = None,
) -> tuple[ViTHighwayForImageClassification, dict]:
    """Load a trained ERQ ViT stage and install the Route-A runtime.

    The remaining ERQ modules retain their existing fast-inference caches,
    while selected linear layers are replaced according to ``policy``.
    Post-hoc full-depth evaluation is disabled so batch=1 inference performs a
    real early exit inside the encoder.
    """

    stage_path = Path(stage_dir)
    checkpoint = stage_path / "model.safetensors"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Stage checkpoint does not exist: {checkpoint}")

    bits = (
        [int(part.strip()) for part in logical_bits.split(",") if part.strip()]
        if isinstance(logical_bits, str)
        else [int(bit) for bit in logical_bits]
    )
    if not bits:
        raise ValueError("logical_bits must contain at least one encoder-layer precision.")

    config = ViTHighwayConfig.from_pretrained(stage_path)
    model = ViTHighwayForImageClassification(config)
    model = prepare_hf_for_quantization(model)
    model = replace_with_quant_modules_hf(
        model,
        {"n_bits": 4, "channel_wise": False},
        {"n_bits": 4, "channel_wise": True},
        mpq_dict={
            "w_precision_distribution": bits,
            "a_precision_distribution": [4] * len(bits),
        },
    )
    model = ErqQuantizationManager._set_replaced_modules(None, model)
    state = load_file(str(checkpoint), device="cpu")
    state = {
        key: value
        for key, value in state.items()
        if "teacher_model" not in key and "full_model" not in key
    }
    load_result = model.load_state_dict(state, strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Route-A ViT checkpoint load was not exact: "
            f"missing={load_result.missing_keys}, unexpected={load_result.unexpected_keys}"
        )

    target_device = torch.device(device)
    set_quant_state(model, input_quant=True, weight_quant=True)
    # Replace large linears on CPU before transferring the model to CUDA.
    model.eval()
    enable_fast_infer(model, torch.device("cpu"), move_to_device=False)
    report = prepare_route_a_model(
        model,
        artifact,
        device=target_device,
        policy=policy,
    )
    # Module.to() leaves unregistered ERQ caches on the original device.
    enable_fast_infer(model, target_device, move_to_device=False)
    if thresholds is not None:
        model.exit_threshold = thresholds
    return model, report
