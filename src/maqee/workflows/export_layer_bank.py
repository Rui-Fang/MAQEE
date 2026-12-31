"""Export a LayerBank for mixed-precision assembly.

Modes:
- quant.layer_bank_source=fp (default): quantize directly from an FP model for each w-bit.
- quant.layer_bank_source=prequant: extract from fixed-precision pre-quantized checkpoints under out/pre_quant.

The resulting bank is later used by stage3 MPQ search to assemble mixed-bit models
without re-running expensive quantization/calibration steps online.
"""

import copy
import os
import tempfile
from dataclasses import asdict

import torch
from loguru import logger

from maqee.config.arguments import DataTrainingArguments, HighwayModelArguments, QuantArguments, TrainingArguments
from maqee.quant import get_quantizer_class
from maqee.quant.layer_bank import collect_quant_module_names, extract_quant_substate
from maqee.training import ExperimentHelper


def _sanitize_model_tag(model_path: str) -> str:
    cleaned = model_path.rstrip("/").split("/")[-1]
    cleaned = cleaned.replace(" ", "_").replace(":", "_").replace("/", "_")
    return cleaned.replace(".", "-") or "model"


def _resolve_prequant_dir(quant_args: QuantArguments, model_args: HighwayModelArguments) -> str:
    tag = _sanitize_model_tag(model_args.model_name_or_path)
    approach = str(quant_args.quantization_approach).upper()
    return os.path.join("out", "pre_quant", approach, f"{tag}_{quant_args.w_bits}w_{quant_args.a_bits}a")


def _find_ckpt_file(prequant_dir: str) -> str:
    candidates = [
        os.path.join(prequant_dir, "model.safetensors"),
        os.path.join(prequant_dir, "pytorch_model.bin"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"No checkpoint found under {prequant_dir}. Tried: {', '.join(os.path.basename(c) for c in candidates)}"
    )


def _parse_bits(bits_str: str) -> list[int]:
    bits = [int(x.strip()) for x in bits_str.split(",") if x.strip()]
    if not bits:
        raise ValueError("layer_bank_bits is empty")
    return bits


def _normalize_source(source: str) -> str:
    s = str(source or "").strip().lower()
    if s in {"fp", "from_fp", "model"}:
        return "fp"
    if s in {"prequant", "pre_quant", "ckpt", "checkpoint"}:
        return "prequant"
    raise ValueError(f"Unsupported quant.layer_bank_source={source!r}. Expected 'fp' or 'prequant'.")


@torch.no_grad()
def main():
    parser_classes = (HighwayModelArguments, DataTrainingArguments, TrainingArguments, QuantArguments)
    exp_helper = ExperimentHelper(
        parser_classes,
        default_config_path="configs/cifar/vit/export_layer_bank.yaml",
        pipeline_stage="export_layer_bank",
    )

    model_args, data_args, training_args, quant_args = exp_helper.get_args()

    dataset = exp_helper.prepare_data_and_processor()
    highway_config = exp_helper.prepare_highway_model_config()
    fp_model = exp_helper.get_highway_model(highway_config).eval()

    q_manager_cls = get_quantizer_class(quant_args.quantization_approach)
    q_manager = q_manager_cls(
        model=fp_model,
        calib_dataset=dataset.get("train") if dataset.get("train") is not None else dataset.get("validation"),
        quant_args=quant_args,
        device=training_args.device,
    )

    bits = _parse_bits(getattr(quant_args, "layer_bank_bits", "3,4,5,6"))
    output_path = getattr(quant_args, "layer_bank_path", None)
    if output_path is None:
        tag = _sanitize_model_tag(model_args.model_name_or_path)
        output_path = os.path.join("out", "layer_bank", str(quant_args.quantization_approach).upper(), f"{tag}.pt")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    meta = {
        "model_name_or_path": model_args.model_name_or_path,
        "quantization_approach": quant_args.quantization_approach,
        "a_bits": quant_args.a_bits,
        "export_bits": bits,
        "layer_bank_source": getattr(quant_args, "layer_bank_source", "fp"),
        "data": {
            "dataset_name": data_args.dataset_name,
        },
        "training_args": {
            "bf16": bool(training_args.bf16),
        },
        "quant_args": asdict(quant_args),
    }

    bits_state: dict[int, dict[str, torch.Tensor]] = {}

    source = _normalize_source(getattr(quant_args, "layer_bank_source", "fp"))
    logger.info(f"Export LayerBank: source={source}, approach={quant_args.quantization_approach}, bits={bits}")

    for bit in bits:
        bit_args = copy.deepcopy(quant_args)
        bit_args.mpq = False
        bit_args.w_bits = int(bit)

        if source == "prequant":
            prequant_dir = _resolve_prequant_dir(bit_args, model_args)
            ckpt_file = _find_ckpt_file(prequant_dir)
            logger.info(f"Loading pre-quant ckpt for {bit}-bit from {ckpt_file}")
            ckpt = exp_helper.load_ckpt(ckpt_file, device="cpu")

            quant_model = q_manager.load_quantized_model(copy.deepcopy(fp_model), ckpt, bit_args)
        else:
            logger.info(f"Quantizing from FP for {bit}-bit (approach={bit_args.quantization_approach})")
            with tempfile.TemporaryDirectory(prefix=f"layerbank_{bit}w{bit_args.a_bits}a_") as tmp_dir:
                quant_model = q_manager.apply_quantization(
                    copy.deepcopy(fp_model),
                    quant_args=bit_args,
                    arch_output_dir=tmp_dir,
                )

        q_names = collect_quant_module_names(quant_model)
        sub = extract_quant_substate(quant_model.state_dict(), q_names)
        bits_state[int(bit)] = sub
        logger.info(f"Exported {len(sub)} tensors for bit={bit}")

        del quant_model
        torch.cuda.empty_cache()

    bank = {"meta": meta, "bits": bits_state}
    torch.save(bank, output_path)
    logger.success(f"LayerBank saved to {output_path}")


if __name__ == "__main__":
    main()
