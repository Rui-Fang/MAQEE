from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import torch
from loguru import logger
from transformers import AutoConfig

from maqee.config.arguments import DataTrainingArguments, HighwayModelArguments, QuantArguments, TrainingArguments
from maqee.quant import get_quantizer_class
from maqee.quant.stage_transition import materialize_spq_stage
from maqee.training import ExperimentHelper
from quantization.mcqueen import McQueenTrainer, convert_erq_to_mcqueen


def _assert_label_mapping(dataset_labels: list[str], checkpoint_id2label: dict) -> None:
    checkpoint_labels = {int(index): str(label) for index, label in checkpoint_id2label.items() if str(index).isdigit()}
    if len(dataset_labels) != len(checkpoint_labels):
        raise ValueError(
            "Checkpoint and evaluation dataset class counts differ: "
            f"checkpoint={len(checkpoint_labels)}, dataset={len(dataset_labels)}"
        )
    mismatches = [
        index
        for index, dataset_label in enumerate(dataset_labels)
        if checkpoint_labels.get(index, "").strip().casefold() != str(dataset_label).strip().casefold()
    ]
    if mismatches:
        examples = [(index, checkpoint_labels.get(index), dataset_labels[index]) for index in mismatches[:5]]
        raise ValueError(f"Checkpoint and evaluation dataset label ordering differs: {examples}")


def _validate_imagenet_checkpoint_labels(model_args, dataset_labels: list[str]) -> None:
    source_config = AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        trust_remote_code=getattr(model_args, "trust_remote_code", False),
    )
    _assert_label_mapping(dataset_labels, source_config.id2label)
    logger.info(
        "Validated exact ImageNet checkpoint/evaluation label ordering for {} classes",
        len(dataset_labels),
    )


def _build_trainer(exp_helper, model, dataset, controller, quant_args):
    return exp_helper.setup_highwaytrainer(
        model=model,
        dataset=dataset,
        trainer_cls=McQueenTrainer,
        trainer_kwargs={
            "mcqueen_controller": controller,
            "mcqueen_target_bits": quant_args.mcqueen_target_bits,
            "mcqueen_budget_start_bits": quant_args.mcqueen_budget_start_bits,
            "mcqueen_budget_warmup_ratio": quant_args.mcqueen_budget_warmup_ratio,
            "mcqueen_budget_tighten_ratio": quant_args.mcqueen_budget_tighten_ratio,
            "mcqueen_bops_gamma": quant_args.mcqueen_bops_gamma,
            "mcqueen_bops_gamma_lr": quant_args.mcqueen_bops_gamma_lr,
            "mcqueen_bops_gamma_max": quant_args.mcqueen_bops_gamma_max,
            "mcqueen_bops_rho": quant_args.mcqueen_bops_rho,
            "mcqueen_precision_lr": quant_args.mcqueen_precision_lr,
            "mcqueen_constant_precision_lr": quant_args.mcqueen_constant_precision_lr,
            "mcqueen_exit_loss_coeff": quant_args.mcqueen_exit_loss_coeff,
            "mcqueen_gradient_masking": quant_args.mcqueen_gradient_masking,
            "mcqueen_gradient_mask_interval": quant_args.mcqueen_gradient_mask_interval,
        },
    )


def main():
    parser_classes = (HighwayModelArguments, DataTrainingArguments, TrainingArguments, QuantArguments)
    exp_helper = ExperimentHelper(
        parser_classes,
        "configs/cifar/vit/mcqueen.yaml",
        pipeline_stage="mcqueen",
    )
    model_args, data_args, training_args, quant_args = exp_helper.get_args()
    dataset_name = data_args.dataset_name.lower()
    if dataset_name != "cifar100" and "imagenet" not in dataset_name:
        raise ValueError("The ViT McQueen workflow supports CIFAR-100 and ImageNet-1K")
    if model_args.backbone.lower() != "vit":
        raise ValueError("The McQueen workflow currently supports the ViT highway backbone")
    if quant_args.quantization_approach.lower() != "erq":
        raise ValueError("McQueen precision search requires the ERQ fake-quant backend")
    if not quant_args.mcqueen_enabled:
        raise ValueError("Set quant.mcqueen_enabled=true")

    dataset = exp_helper.prepare_data_and_processor()
    if "imagenet" in dataset_name:
        _validate_imagenet_checkpoint_labels(model_args, exp_helper.labels)
    config = exp_helper.prepare_highway_model_config()
    base_fp_model = exp_helper.get_highway_model(config).eval()
    base_fp_model.mcqueen_patience = int(quant_args.mcqueen_patience)
    output_dir = Path(exp_helper.get_base_output_dir())
    original_output_dir = training_args.output_dir

    # Single-exit checkpoints leave the intermediate heads untrained.
    if training_args.do_train and float(quant_args.mcqueen_ee_epochs) > 0:
        training_args.num_train_epochs = float(quant_args.mcqueen_ee_epochs)
        training_args.output_dir = os.path.join(original_output_dir, "fp_ee")
        fp_trainer = exp_helper.setup_highwaytrainer(model=base_fp_model, dataset=dataset)
        logger.info("Starting full-precision multi-exit training before ERQ")
        fp_trainer.train()
        fp_trainer.save_model(training_args.output_dir)
        fp_trainer.release_dataloader_workers()
        base_fp_model = fp_trainer.model.cpu()
        del fp_trainer
        torch.cuda.empty_cache()
    else:
        logger.warning(
            "Skipping full-precision multi-exit training; model.model_name_or_path "
            "must already contain trained highway heads."
        )

    initial_quant_args = copy.deepcopy(quant_args)
    initial_quant_args.w_bits = int(quant_args.mcqueen_max_bits)
    initial_quant_args.a_bits = int(quant_args.mcqueen_max_bits)
    initial_quant_args.mpq = False
    initial_quant_args.w_precision_distribution = ",".join(
        [str(initial_quant_args.w_bits)] * int(base_fp_model.total_layers)
    )
    initial_quant_args.a_precision_distribution = ",".join(
        [str(initial_quant_args.a_bits)] * int(base_fp_model.total_layers)
    )

    calibration_dir = output_dir / "initial_erq"
    q_manager_cls = get_quantizer_class("erq")
    q_manager = q_manager_cls(
        model=base_fp_model,
        calib_dataset=dataset.get("validation"),
        quant_args=initial_quant_args,
        device=training_args.device,
    )
    model = materialize_spq_stage(
        base_fp_model=base_fp_model,
        quantization_manager=q_manager,
        stage_quant_args=initial_quant_args,
        stage_output_dir=str(calibration_dir),
    )
    del base_fp_model
    model.mcqueen_patience = int(quant_args.mcqueen_patience)
    controller = convert_erq_to_mcqueen(
        model,
        min_bits=quant_args.mcqueen_min_bits,
        max_bits=quant_args.mcqueen_max_bits,
    )
    logger.info("Converted {} ERQ operations to McQueen PDQ", len(controller.entries))

    training_args.num_train_epochs = float(quant_args.mcqueen_search_epochs)
    training_args.output_dir = os.path.join(original_output_dir, "search")
    trainer = _build_trainer(exp_helper, model, dataset, controller, quant_args)
    if training_args.do_train:
        logger.info("Starting differentiable McQueen precision search on GPU")
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
    controller.save_precision_report(output_dir / "precision_search.json")
    continuous_bops = float(controller.normalized_bops().detach().cpu())
    rounded_bops_before_projection = controller.rounded_normalized_bops()
    target_bops = (float(quant_args.mcqueen_target_bits) / 32.0) ** 2
    logger.info(
        "McQueen search completed: equivalent_bits={:.4f}, rounded_normalized_bops={:.8f}, target={:.8f}",
        float(controller.equivalent_bits().detach().cpu()),
        rounded_bops_before_projection,
        target_bops,
    )
    continuous_relative_error = abs(continuous_bops / target_bops - 1.0)
    if continuous_relative_error > float(quant_args.mcqueen_search_budget_tolerance):
        raise RuntimeError(
            "McQueen continuous search did not converge to its BOP budget: "
            f"relative_error={continuous_relative_error:.6f}, "
            f"tolerance={float(quant_args.mcqueen_search_budget_tolerance):.6f}. "
            "Refusing to substitute a large post-hoc precision projection for learned allocation."
        )

    projected_shift = controller.project_to_budget(quant_args.mcqueen_target_bits)
    if projected_shift > 0:
        logger.warning(
            "Search exceeded the discrete budget; projected precisions downward by {:.4f} bits before hardening",
            projected_shift,
        )
    hardened = controller.harden()
    hardened_bops = controller.rounded_normalized_bops()
    if hardened_bops > target_bops + 1.0e-12:
        raise RuntimeError(f"Hardened McQueen assignment exceeds target BOP budget: {hardened_bops} > {target_bops}")
    (output_dir / "hardened_precision.json").write_text(json.dumps(hardened, indent=2, sort_keys=True) + "\n")
    (output_dir / "budget_summary.json").write_text(
        json.dumps(
            {
                "continuous_normalized_bops": continuous_bops,
                "continuous_relative_error": continuous_relative_error,
                "final_bops_gamma": trainer.mcqueen_bops_gamma,
                "rounded_normalized_bops_before_projection": rounded_bops_before_projection,
                "projected_shift": projected_shift,
                "hardened_normalized_bops": hardened_bops,
                "target_normalized_bops": target_bops,
                "hardened_equivalent_bits": 32.0 * hardened_bops**0.5,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    logger.info(
        "Hardened {} quantizers at normalized_bops={:.8f} (equivalent_bits={:.4f})",
        len(hardened),
        hardened_bops,
        32.0 * hardened_bops**0.5,
    )
    trainer.release_dataloader_workers()

    if training_args.do_train and float(quant_args.mcqueen_finetune_epochs) > 0:
        training_args.num_train_epochs = float(quant_args.mcqueen_finetune_epochs)
        training_args.output_dir = os.path.join(original_output_dir, "finetune")
        finetune_trainer = exp_helper.setup_highwaytrainer(model=model, dataset=dataset)
        logger.info("Starting accelerated fixed-precision quantized fine-tuning without search-time gradient masking")
        finetune_trainer.train()
        trainer = finetune_trainer

    trainer.save_model(str(output_dir / "final"))
    controller.save_precision_report(output_dir / "final_precision.json")
    if training_args.do_eval:
        evaluation_dir = output_dir / "evaluation"
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        trainer.args.output_dir = str(evaluation_dir)
        trainer.bops_per_exit_path_override = controller.bops_per_exit_path()
        metrics = trainer.evaluate()
        trainer.log_metrics("mcqueen_eval", metrics)
        trainer.save_metrics("mcqueen_eval", metrics)
        curve_metrics = trainer.simulate_and_plot(model_args.target_acc, dataset.get("validation"))
        (evaluation_dir / "curve_metrics.json").write_text(json.dumps(curve_metrics, indent=2, sort_keys=True) + "\n")
        logger.info("Saved McQueen exit/BOPs versus accuracy evaluation to {}", evaluation_dir)
    controller.close()


if __name__ == "__main__":
    main()
