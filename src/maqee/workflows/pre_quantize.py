"""
Run a single fixed-precision quantization pass and save the checkpoint for reuse.

The output directory follows the pattern:
    out/pre_quant/<APPROACH>/<model_tag>_<w_bits>w_<a_bits>a
"""

import copy
import json
import os
from dataclasses import asdict

from loguru import logger

from maqee.config.arguments import DataTrainingArguments, HighwayModelArguments, QuantArguments, TrainingArguments
from maqee.quant import get_quantizer_class
from maqee.training import ExperimentHelper


def _sanitize_model_tag(model_path: str) -> str:
    cleaned = model_path.rstrip("/").split("/")[-1]
    cleaned = cleaned.replace(" ", "_").replace(":", "_").replace("/", "_")
    return cleaned.replace(".", "-") or "model"


def _flatten_stage_bits(quant_args: QuantArguments) -> QuantArguments:
    """Use the first stage config if stages are provided."""
    if quant_args.stages:
        stage = quant_args.stages[0]
        if stage.get("w_precision_distribution") is not None or stage.get("a_precision_distribution") is not None:
            raise ValueError(
                "`maqee pre-quantize` only supports fixed-precision runs. "
                "Remove *_precision_distribution from quant.stages[0] and set w_bits/a_bits instead."
            )
        quant_args.w_bits = stage.get("w_bits", stage.get("w", quant_args.w_bits))
        quant_args.a_bits = stage.get("a_bits", stage.get("a", quant_args.a_bits))
        quant_args.mpq = stage.get("mpq", quant_args.mpq)
        if quant_args.mpq:
            raise ValueError(
                "`maqee pre-quantize` only supports fixed-precision runs. Set quant.stages[0].mpq: false (or remove it)."
            )
    return quant_args


def _resolve_output_dir(quant_args: QuantArguments, model_args: HighwayModelArguments):
    """Build the target directory like out/pre_quant/ERQ/<model>_4w_4a."""
    base_root = os.environ.get("PRE_QUANT_ROOT", "out/pre_quant")
    approach_dir = quant_args.quantization_approach.upper()
    model_tag = _sanitize_model_tag(model_args.model_name_or_path)
    run_tag = f"{model_tag}_{quant_args.w_bits}w_{quant_args.a_bits}a"
    return os.path.join(base_root, approach_dir, run_tag)


def main():
    parser_classes = (HighwayModelArguments, DataTrainingArguments, TrainingArguments, QuantArguments)
    exp_helper = ExperimentHelper(
        parser_classes,
        "configs/imagenet/vit/stage2.yaml",
        pipeline_stage="pre_quant",
    )
    model_args, data_args, training_args, quant_args = exp_helper.get_args()
    quant_args = _flatten_stage_bits(quant_args)

    quant_output_dir = _resolve_output_dir(quant_args, model_args)
    os.makedirs(quant_output_dir, exist_ok=True)
    training_args.output_dir = quant_output_dir

    dataset = exp_helper.prepare_data_and_processor()
    highway_config = exp_helper.prepare_highway_model_config()
    base_model = exp_helper.get_highway_model(highway_config).eval()

    q_manager_cls = get_quantizer_class(quant_args.quantization_approach)
    q_manager = q_manager_cls(
        model=base_model,
        calib_dataset=dataset.get("validation"),
        quant_args=quant_args,
        device=training_args.device,
    )

    logger.info(
        f"Running fixed quantization for {model_args.model_name_or_path} "
        f"with {quant_args.w_bits}w/{quant_args.a_bits}a (mpq={quant_args.mpq})."
    )
    quantized_model = q_manager.apply_quantization(
        copy.deepcopy(base_model),
        quant_args,
        arch_output_dir=quant_output_dir,
    )

    logger.info(f"Saving quantized checkpoint to {quant_output_dir}")
    quantized_model.save_pretrained(quant_output_dir, safe_serialization=True)

    summary = {
        "model_name_or_path": model_args.model_name_or_path,
        "quantization_approach": quant_args.quantization_approach,
        "w_bits": quant_args.w_bits,
        "a_bits": quant_args.a_bits,
        "mpq": quant_args.mpq,
        "calib_batch_size": quant_args.calib_batch_size,
        "output_dir": quant_output_dir,
    }
    try:
        summary["calibration_accuracy"] = q_manager.compute_accuracy(quantized_model)
    except Exception as exc:  # pragma: no cover - best effort metric
        logger.warning(f"Failed to compute calibration accuracy: {exc}")

    with open(os.path.join(quant_output_dir, "quant_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(quant_output_dir, "quant_args.json"), "w") as f:
        json.dump(asdict(quant_args), f, indent=2)

    logger.success(f"Fixed-precision quantization complete. Output: {quant_output_dir}")


if __name__ == "__main__":
    main()
