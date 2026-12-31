import json
import os

import torch
from loguru import logger

from maqee.config.arguments import DataTrainingArguments, HighwayModelArguments, QuantArguments, TrainingArguments
from maqee.eval.reports import generate_quant_report
from maqee.quant import disable_fast_infer, enable_fast_infer, get_quantizer_class
from maqee.search.bops import create_bops_config_from_model
from maqee.search.strategy import SearchStrategy
from maqee.training import ExperimentHelper


@torch.no_grad()
def main():
    parser_classes = (HighwayModelArguments, DataTrainingArguments, TrainingArguments, QuantArguments)
    exp_helper = ExperimentHelper(parser_classes, "configs/cifar/vit/infer.yaml")
    model_args, data_args, training_args, quant_args = exp_helper.get_args()
    dataset = exp_helper.prepare_data_and_processor()
    highway_config = exp_helper.prepare_highway_model_config()
    base_fp_model = exp_helper.get_highway_model(config=highway_config)

    q_manager_class = get_quantizer_class(quant_args.quantization_approach)

    quantization_manager = q_manager_class(
        model=base_fp_model,
        calib_dataset=dataset.get("train"),
        quant_args=quant_args,
        device=training_args.device,
    )

    if not getattr(training_args, "output_dir", None):
        training_args.output_dir = exp_helper.get_base_output_dir()
    os.makedirs(training_args.output_dir, exist_ok=True)
    if quant_args.quantized_model_ckpt is not None:
        ckpt = exp_helper.load_ckpt(quant_args.quantized_model_ckpt)
        quantized_model = quantization_manager.load_quantized_model(base_fp_model, ckpt, quant_args)
        quantized_model.eval()
        quantized_model = quantized_model.to(training_args.device)
    else:
        if quant_args.w_bits <= 16:
            quantized_model = quantization_manager.apply_quantization(
                base_fp_model,
                quant_args,
                arch_output_dir=training_args.output_dir,
            )
        else:
            quantized_model = quantization_manager._apply_injection(base_fp_model)
            quantized_model.exit_threshold = model_args.threshold

    if hasattr(quantized_model, "exit_threshold"):
        quantized_model.exit_threshold = model_args.threshold

    trainer = exp_helper.setup_highwaytrainer(model=quantized_model, dataset=dataset)

    if getattr(model_args, "teacher_model_ckpt", None):
        teacher_model = exp_helper.prepare_teacher_model()
        exp_helper.teacher_sanity_test(trainer=trainer, teacher_model=teacher_model, max_batches=2)
        trainer.model.set_teacher_model(teacher_model)
        if getattr(quant_args, "full_model_distillation", False):
            logger.info("Teacher model loaded for SQNR computation and teacher-agreement metrics.")
        else:
            logger.info("Teacher model loaded for metrics (full_model_distillation=False).")

    if quant_args.mpq:
        w_bits = quant_args.get_precision_list("w")
        a_bits = quant_args.get_precision_list("a")
        if not w_bits:
            w_bits = quant_args.w_bits
        if not a_bits:
            a_bits = quant_args.a_bits
    else:
        w_bits = quant_args.w_bits
        a_bits = quant_args.a_bits

    trainer.bops_config = create_bops_config_from_model(
        quantized_model,
        w_bits=w_bits,
        a_bits=a_bits,
    )

    if training_args.do_eval:
        logger.info("Starting evaluation...")

        fast_infer_enabled = False
        if getattr(quant_args, "quantization_approach", "").lower() == "erq":
            enable_fast_infer(trainer.model, torch.device(training_args.device), offload_fp_weight=False)
            fast_infer_enabled = True

        metrics_after_ft = trainer.simulate_and_plot(model_args.target_acc)
        logger.info(json.dumps(metrics_after_ft, indent=4))
        trainer.log_metrics("eval", metrics_after_ft)
        trainer.save_metrics("eval", metrics_after_ft)
        logger.info("Evaluation finished for stage.")

        if fast_infer_enabled:
            disable_fast_infer(trainer.model, torch.device(training_args.device))

        sim_pth_path = os.path.join(training_args.output_dir, "final_exit_layer_vs_accuracy.pth")
        sim_results = None
        if os.path.exists(sim_pth_path):
            sim_data = torch.load(sim_pth_path, weights_only=False)
            sim_results = {
                "avg_exit_layers": sim_data.get("avg_exit_layers", []),
                "accuracies": sim_data.get("accuracies", []),
                "average_bops": sim_data.get("average_bops", []),
                "thresholds": sim_data.get("thresholds", []),
            }

        sqnr_metrics = None
        if getattr(trainer.model, "teacher_model", None) is not None:
            sqnr_eval_dataset = dataset.get("train") if hasattr(dataset, "get") else None
            if sqnr_eval_dataset is None:
                sqnr_eval_dataset = dataset.get("validation") if hasattr(dataset, "get") else None

            if sqnr_eval_dataset is not None and hasattr(sqnr_eval_dataset, "select"):
                sample_cap = getattr(quant_args, "calib_size", None) or getattr(quant_args, "calib_batch_size", None)
                if sample_cap is not None:
                    sample_size = min(len(sqnr_eval_dataset), int(sample_cap))
                    sqnr_eval_dataset = sqnr_eval_dataset.select(range(sample_size))
                    logger.info(f"SQNR will use subset: {sample_size} samples (cap={sample_cap}).")

            search_strategy = SearchStrategy(trainer, quant_args=quant_args)
            sqnr_raw = search_strategy.evaluate_layerwise_sqnr(sqnr_eval_dataset)
            sqnr_metrics = sqnr_raw if isinstance(sqnr_raw, dict) and "skipped" not in str(sqnr_raw) else None
            logger.info(f"SQNR computed: {len(sqnr_metrics) if sqnr_metrics else 0} layers")

        total_layers = getattr(trainer.model, "total_layers", None)
        if total_layers is None:
            total_layers = getattr(getattr(trainer.model, "config", None), "num_hidden_layers", 0) or 0
        if isinstance(w_bits, list) and total_layers:
            bitwidth_dist = list(w_bits)[: int(total_layers)]
            if len(bitwidth_dist) < int(total_layers):
                bitwidth_dist = bitwidth_dist + [int(bitwidth_dist[-1])] * (int(total_layers) - len(bitwidth_dist))
        else:
            bitwidth_dist = [int(w_bits)] * int(total_layers) if total_layers else []

        stage_name = getattr(training_args, "run_name", None) or "eval"
        generate_quant_report(
            trainer=trainer,
            output_dir=training_args.output_dir,
            stage_name=stage_name,
            sqnr_metrics=sqnr_metrics,
            simulation_results=sim_results,
            bitwidth_distribution=bitwidth_dist,
            target_accuracy=model_args.target_acc,
            phase="after_train",
        )

    logger.success(f"{training_args.run_name} finished.")


if __name__ == "__main__":
    main()
