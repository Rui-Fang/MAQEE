import copy
import gc
import json
import os

import torch
from loguru import logger

from maqee.config.arguments import DataTrainingArguments, HighwayModelArguments, QuantArguments, TrainingArguments
from maqee.eval.reports import collect_visualization_data, generate_quant_report
from maqee.quant import disable_fast_infer, enable_fast_infer, get_quantizer_class
from maqee.quant.stage_transition import QuantCheckpointSource, materialize_spq_stage
from maqee.search.bops import create_bops_config_from_model
from maqee.search.strategy import SearchStrategy
from maqee.training import ExperimentHelper


def main():
    parser_classes = (HighwayModelArguments, DataTrainingArguments, TrainingArguments, QuantArguments)
    exp_helper = ExperimentHelper(
        parser_classes, "configs/cifar/vit/stage2.yaml", pipeline_stage="stage2_spq"
    )
    base_output_dir = exp_helper.get_base_output_dir()
    model_args, data_args, training_args, quant_args = exp_helper.get_args()
    dataset = exp_helper.prepare_data_and_processor()
    highway_model_config = exp_helper.prepare_highway_model_config()

    for key in ["hete_coefficient", "homo_coefficient", "output_hidden_states", "qdistill_coeff"]:
        if hasattr(model_args, key):
            setattr(highway_model_config, key, getattr(model_args, key))

    if quant_args.stages:
        quantization_stages = quant_args.stages
    else:
        quantization_stages = [
            {"w_bits": 4, "a_bits": 4, "mpq": quant_args.mpq},
        ]

    logger.info("quantization_stages:" + json.dumps(quantization_stages, indent=4))
    current_model_path = model_args.model_name_or_path
    original_quant_args = copy.deepcopy(quant_args)

    base_fp_model = exp_helper.get_highway_model(highway_model_config)
    base_fp_model.eval()

    q_manager_class = get_quantizer_class(quant_args.quantization_approach)
    q_manager = q_manager_class(
        model=base_fp_model,
        calib_dataset=dataset.get("validation"),
        quant_args=quant_args,
        device=training_args.device,
    )

    for quant_step_idx, stage_setting in enumerate(quantization_stages):
        stage_quant_args = copy.deepcopy(original_quant_args)

        if "w" in stage_setting:
            stage_setting["w_bits"] = stage_setting.pop("w")
        if "a" in stage_setting:
            stage_setting["a_bits"] = stage_setting.pop("a")

        for setting_key, setting_value in stage_setting.items():
            if setting_key == "w_bits" and isinstance(setting_value, list):
                raise ValueError(
                    "quant.stages[].w_bits must be an int. "
                    "Use quant.stages[].w_precision_distribution for per-layer bits."
                )
            if setting_key == "a_bits" and isinstance(setting_value, list):
                raise ValueError(
                    "quant.stages[].a_bits must be an int. "
                    "Use quant.stages[].a_precision_distribution for per-layer bits."
                )

            if setting_key == "w_precision_distribution":
                logger.info("Detected w_precision_distribution, enabling MPQ for this stage.")
                stage_quant_args.mpq = True
                stage_quant_args.w_precision_distribution = setting_value
                stage_quant_args.w_bits = max(int(x) for x in stage_quant_args.get_precision_list("w"))
                continue
            if setting_key == "a_precision_distribution":
                logger.info("Detected a_precision_distribution, enabling MPQ for this stage.")
                stage_quant_args.mpq = True
                stage_quant_args.a_precision_distribution = setting_value
                stage_quant_args.a_bits = max(int(x) for x in stage_quant_args.get_precision_list("a"))
                continue
            elif hasattr(stage_quant_args, setting_key):
                setattr(stage_quant_args, setting_key, setting_value)

        stage_w_bits = stage_setting["w_bits"]
        stage_a_bits = stage_setting["a_bits"]
        stage_name = f"step_{quant_step_idx + 1}_{stage_w_bits}w_{stage_a_bits}a_mpq_{str(stage_setting.get('mpq', False)).lower()}"

        stage_output_dir = os.path.join(base_output_dir, stage_name)
        training_args.output_dir = stage_output_dir
        os.makedirs(stage_output_dir, exist_ok=True)

        logger.info(f"--- Starting Quant Step {quant_step_idx + 1}: ---")
        logger.info(json.dumps(stage_setting, indent=4))

        source = None
        if quant_step_idx > 0 or quant_args.quantized_model_ckpt:
            previous_quant_args = copy.deepcopy(quant_args)
            quantized_ckpt_path = current_model_path if quant_step_idx > 0 else quant_args.quantized_model_ckpt
            if quant_step_idx > 0:
                prev_stage_config = quantization_stages[quant_step_idx - 1]
                for key, val in prev_stage_config.items():
                    if hasattr(previous_quant_args, key):
                        setattr(previous_quant_args, key, val)
            else:
                checkpoint_w_bits, checkpoint_a_bits = quant_args.get_checkpoint_bits()
                previous_quant_args.w_bits = checkpoint_w_bits
                previous_quant_args.a_bits = checkpoint_a_bits
            logger.info(f"Previous w:{previous_quant_args.w_bits}, a:{previous_quant_args.a_bits}")
            source = QuantCheckpointSource(
                state_dict=exp_helper.load_ckpt(quantized_ckpt_path, device="cpu"),
                quant_args=previous_quant_args,
                w_bits=int(previous_quant_args.w_bits),
                a_bits=int(previous_quant_args.a_bits),
                path=quantized_ckpt_path,
            )

        quantized_model = materialize_spq_stage(
            base_fp_model=base_fp_model,
            quantization_manager=q_manager,
            stage_quant_args=stage_quant_args,
            stage_output_dir=stage_output_dir,
            source=source,
        )

        logger.info(f"Quantization finished for step {quant_step_idx + 1}.")
        with open(f"{stage_output_dir}/quantized_model_step_{quant_step_idx + 1}.txt", "w") as f:
            f.write(str(quantized_model))

        quantized_model = quantized_model.to(training_args.device)
        trainer = exp_helper.setup_highwaytrainer(
            model=quantized_model,
            dataset=dataset,
        )
        logger.info(f"Initialized trainer for step {quant_step_idx + 1}.")
        del quantized_model

        trainer.bops_config = create_bops_config_from_model(
            trainer.model,
            w_bits=stage_w_bits,
            a_bits=stage_a_bits,
        )

        before_train_data = None
        sqnr_before = None
        bitwidth_dist = (
            [stage_w_bits] * trainer.model.total_layers if isinstance(stage_w_bits, int) else list(stage_w_bits)
        )

        teacher_model_for_metrics = None
        if getattr(model_args, "teacher_model_ckpt", None):
            teacher_model_for_metrics = exp_helper.prepare_teacher_model()
            if quant_args.full_model_distillation:
                trainer.model.set_teacher_model(teacher_model_for_metrics)
                logger.info("Teacher model loaded for distillation + SQNR + teacher-agreement metrics.")
            else:
                logger.info("Teacher model loaded for metrics only (will not be used for training distillation).")

        if quant_args.quantization_approach.lower() == "erq":
            enable_fast_infer(trainer.model, torch.device(training_args.device), offload_fp_weight=True)
        logger.info(f"Starting pre-FT evaluation {quant_step_idx + 1}...")
        if teacher_model_for_metrics is not None and not quant_args.full_model_distillation:
            trainer.model.set_teacher_model(teacher_model_for_metrics)

        metrics_before_ft = trainer.simulate_and_plot(model_args.target_acc)
        trainer.log_metrics(f"step_{quant_step_idx + 1}_before_FT", metrics_before_ft)
        trainer.save_metrics(f"step_{quant_step_idx + 1}_before_FT", metrics_before_ft)
        logger.info(f"Pre-FT evaluation Results: {metrics_before_ft}")

        sim_pth_path = os.path.join(stage_output_dir, "final_exit_layer_vs_accuracy.pth")
        sim_results_before = None
        if os.path.exists(sim_pth_path):
            sim_data = torch.load(sim_pth_path, weights_only=False)
            sim_results_before = {
                "avg_exit_layers": sim_data.get("avg_exit_layers", []),
                "accuracies": sim_data.get("accuracies", []),
                "average_bops": sim_data.get("average_bops", []),
                "thresholds": sim_data.get("thresholds", []),
            }

        sqnr_before = None
        if trainer.model.teacher_model is not None:
            sqnr_eval_dataset = dataset.get("train") if hasattr(dataset, "get") else None
            if sqnr_eval_dataset is not None and hasattr(sqnr_eval_dataset, "select"):
                sample_cap = quant_args.calib_size or quant_args.calib_batch_size or 256
                sample_size = min(len(sqnr_eval_dataset), sample_cap)
                sqnr_eval_dataset = sqnr_eval_dataset.select(range(sample_size))
                logger.info(f"SQNR will use subset of train data: {sample_size} samples (cap={sample_cap}).")

            search_strategy = SearchStrategy(trainer, quant_args=quant_args)
            sqnr_raw = search_strategy.evaluate_layerwise_sqnr(sqnr_eval_dataset)
            sqnr_before = sqnr_raw if isinstance(sqnr_raw, dict) and "skipped" not in str(sqnr_raw) else None
            logger.info(f"Before-train SQNR computed: {len(sqnr_before) if sqnr_before else 0} layers")

        before_train_data = collect_visualization_data(
            trainer=trainer,
            stage_name=stage_name,
            sqnr_metrics=sqnr_before,
            simulation_results=sim_results_before,
            bitwidth_distribution=bitwidth_dist,
            target_accuracy=model_args.target_acc,
            phase="before_train",
        )
        generate_quant_report(
            trainer=trainer,
            output_dir=stage_output_dir,
            stage_name=stage_name,
            sqnr_metrics=sqnr_before,
            simulation_results=sim_results_before,
            bitwidth_distribution=bitwidth_dist,
            target_accuracy=model_args.target_acc,
            phase="before_train",
        )

        if teacher_model_for_metrics is not None and not quant_args.full_model_distillation:
            trainer.model.remove_teacher_model()

        if quant_args.quantization_approach.lower() == "erq":
            disable_fast_infer(trainer.model, torch.device(training_args.device))

        pre_ft_checkpoint_dir = os.path.join(stage_output_dir, "pre_ft")
        trainer.save_model(pre_ft_checkpoint_dir)
        logger.info(f"Saved pre-fine-tuning quantized checkpoint to {pre_ft_checkpoint_dir}.")

        if training_args.do_train:
            logger.info(f"Start fine-tuning for step {quant_step_idx + 1}...")
            exp_helper.run_train(trainer)
            logger.info(f"Fine-tuning finished for step {quant_step_idx + 1}.")
            trainer.release_dataloader_workers()
            gc.collect()
        else:
            logger.warning(f"Skipping fine-tuning for step {quant_step_idx + 1} as do_train is False.")

        original_quant_args = copy.deepcopy(quant_args)
        trainer.save_model(stage_output_dir)
        current_model_path = stage_output_dir + "/model.safetensors"
        logger.info(f"Starting evaluation for step {quant_step_idx + 1} after fine-tuning...")

        histogram_data = None

        if teacher_model_for_metrics is not None and not quant_args.full_model_distillation:
            trainer.model.set_teacher_model(teacher_model_for_metrics)

        metrics_after_ft = trainer.simulate_and_plot(model_args.target_acc)
        trainer.save_metrics(f"step_{quant_step_idx + 1}_eval", metrics_after_ft)
        logger.info(f"Finished. evaluation Results: {metrics_after_ft}")

        sim_pth_path = os.path.join(stage_output_dir, "final_exit_layer_vs_accuracy.pth")
        sim_results_after = None
        if os.path.exists(sim_pth_path):
            sim_data = torch.load(sim_pth_path, weights_only=False)
            sim_results_after = {
                "avg_exit_layers": sim_data.get("avg_exit_layers", []),
                "accuracies": sim_data.get("accuracies", []),
                "average_bops": sim_data.get("average_bops", []),
                "thresholds": sim_data.get("thresholds", []),
            }

        sqnr_after = None
        if trainer.model.teacher_model is not None:
            sqnr_eval_dataset = dataset.get("train") if hasattr(dataset, "get") else None
            if sqnr_eval_dataset is not None and hasattr(sqnr_eval_dataset, "select"):
                sample_cap = quant_args.calib_size or quant_args.calib_batch_size or 256
                sample_size = min(len(sqnr_eval_dataset), sample_cap)
                sqnr_eval_dataset = sqnr_eval_dataset.select(range(sample_size))
            search_strategy = SearchStrategy(trainer, quant_args=quant_args)
            sqnr_after = search_strategy.evaluate_layerwise_sqnr(sqnr_eval_dataset)
            if "skipped" in str(sqnr_after):
                sqnr_after = None
            logger.info(f"After-train SQNR computed: {len(sqnr_after) if sqnr_after else 0} layers")

        generate_quant_report(
            trainer=trainer,
            output_dir=stage_output_dir,
            stage_name=stage_name,
            sqnr_metrics=sqnr_after,
            simulation_results=sim_results_after,
            bitwidth_distribution=bitwidth_dist,
            target_accuracy=model_args.target_acc,
            phase="after_train",
            before_train_data=before_train_data,
            histogram_data=histogram_data,
        )

        if teacher_model_for_metrics is not None and not quant_args.full_model_distillation:
            trainer.model.remove_teacher_model()

        torch.cuda.empty_cache()
        del trainer

    logger.success(f"{training_args.run_name} finished successfully.")


if __name__ == "__main__":
    main()
