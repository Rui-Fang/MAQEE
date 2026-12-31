import copy
import gc
import json
import os
from itertools import count
from pathlib import Path

import torch
from loguru import logger

from maqee.config.arguments import DataTrainingArguments, HighwayModelArguments, QuantArguments, TrainingArguments
from maqee.eval.reports import collect_visualization_data, generate_quant_report
from maqee.quant import LayerBank, get_quantizer_class
from maqee.quant.stage_transition import (
    MpqCheckpointSource,
    MpqWarmStart,
    materialize_mpq_stage,
    resolve_mpq_trainer_checkpoint,
    write_mpq_stage_manifest,
)
from maqee.search.bops import create_bops_config_from_model
from maqee.search.mpq import (
    assert_quant_is_enabled_when_expected,
    build_calib_dataset,
    dump_model_architecture,
    extract_eval_accuracy,
    extract_eval_bops,
    jsonable_metrics,
    run_train_with_optional_profiler,
    sanity_test_base_fp_model,
    simulate_curve_in_memory,
)
from maqee.search.strategy import SearchStrategy
from maqee.training import ExperimentHelper
from trainer.bops import compute_bops


def _atomic_write_json(path: str | Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def _candidate_round(candidate: dict) -> int:
    return int(candidate.get("round", -1))


def _persist_threshold_policy(
    *,
    model,
    stage_output_dir: str | Path,
    thresholds: list[float],
    bitwidth: list[int],
    calibration_metrics: dict,
    validation_metrics: dict,
    real_exit_b1_metrics: dict,
) -> dict:
    """Make the searched EE policy part of the deployable stage artifact."""
    normalized_thresholds = [float(value) for value in thresholds]
    normalized_bitwidth = [int(value) for value in bitwidth]
    model.config.threshold = normalized_thresholds
    policy = {
        "format_version": 1,
        "thresholds": normalized_thresholds,
        "bitwidth": normalized_bitwidth,
        "average_weight_bits": sum(normalized_bitwidth) / len(normalized_bitwidth),
        "calibration_metrics": jsonable_metrics(calibration_metrics),
        "validation_metrics": jsonable_metrics(validation_metrics),
        "real_exit_b1_metrics": jsonable_metrics(real_exit_b1_metrics),
    }
    _atomic_write_json(Path(stage_output_dir) / "threshold_policy.json", policy)
    return policy


def _finalize_deployment_selection(
    *,
    base_output_dir: str | Path,
    best: dict,
    target_acc: float,
) -> dict:
    """Promote the selected round with a self-contained threshold policy."""
    stage_dir = Path(str(best["output_dir"]))
    config_path = stage_dir / "config.json"
    model_path = stage_dir / "model.safetensors"
    if not config_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(
            "Selected MPQ stage is not deployable: "
            f"config_exists={config_path.is_file()}, model_exists={model_path.is_file()}, "
            f"stage={stage_dir}"
        )

    thresholds = [float(value) for value in best.get("thresholds", [])]
    if not thresholds:
        raise ValueError("Selected MPQ candidate has no persisted thresholds.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["threshold"] = thresholds
    _atomic_write_json(config_path, config)

    manifest = {
        "format_version": 2,
        "selected_round": _candidate_round(best),
        "checkpoint": str(model_path),
        "config": str(config_path),
        "threshold_policy": str(stage_dir / "threshold_policy.json"),
        "thresholds": thresholds,
        "bitwidth": [int(value) for value in best["bitwidth"]],
        "average_weight_bits": sum(int(value) for value in best["bitwidth"])
        / len(best["bitwidth"]),
        "target_acc": float(target_acc),
        "validation_accuracy": best.get("acc"),
        "expected_bops": best.get("bops"),
        "validation_metrics": best.get("metrics", {}),
        "real_exit_b1_metrics": best.get("real_exit_b1_metrics", {}),
    }
    _atomic_write_json(Path(base_output_dir) / "deployment_manifest.json", manifest)
    return manifest


def _evaluate_real_exit_batch1(trainer, eval_dataset) -> dict:
    """Measure the deployed early-exit path one sample at a time."""
    model = trainer.model
    previous_posthoc = bool(getattr(model, "_posthoc_eval_enabled", True))
    previous_batch_size = int(trainer.args.per_device_eval_batch_size)
    try:
        model._posthoc_eval_enabled = False
        trainer.args.per_device_eval_batch_size = 1
        metrics = trainer.evaluate(
            eval_dataset=eval_dataset,
            metric_key_prefix="real_exit_b1",
        )
    finally:
        trainer.args.per_device_eval_batch_size = previous_batch_size
        model._posthoc_eval_enabled = previous_posthoc
    logger.info("Real early-exit batch-1 metrics: {}", jsonable_metrics(metrics))
    return metrics


def _parse_layer_bits(raw_bits, *, num_layers: int, name: str) -> list[int]:
    if isinstance(raw_bits, str):
        bits = [int(value.strip()) for value in raw_bits.split(",") if value.strip()]
    else:
        bits = [int(value) for value in raw_bits]
    if len(bits) != int(num_layers):
        raise ValueError(f"{name} has {len(bits)} entries; expected {num_layers}.")
    return bits


def _evaluate_fixed_threshold_stage(
    *,
    trainer,
    eval_dataset,
    stage_output_dir: str,
    bitwidth: list[int],
    thresholds,
) -> dict:
    """Evaluate one fixed-allocation ablation without any threshold scan."""
    trainer.model.exit_threshold = thresholds
    metrics = trainer.evaluate(eval_dataset=eval_dataset)
    exit_counts = {
        layer: int(metrics.get(f"eval_exit_at/layer_{layer}", 0))
        for layer in range(1, int(trainer.model.total_layers) + 1)
    }
    bops_metrics = compute_bops(
        trainer.model,
        trainer.bops_config,
        exit_counts,
        is_early_exit_model=True,
    )
    metrics.update(
        {
            f"eval_{key}": value
            for key, value in bops_metrics.items()
            if isinstance(value, (int, float))
        }
    )
    real_exit_b1_metrics = _evaluate_real_exit_batch1(trainer, eval_dataset)

    if isinstance(thresholds, torch.Tensor):
        threshold_list = [float(value) for value in thresholds.detach().cpu().tolist()]
    elif isinstance(thresholds, (int, float)):
        threshold_list = [float(thresholds)] * len(trainer.model.position_exits)
    else:
        threshold_list = [float(value) for value in thresholds]

    trainer.log_metrics("eval", metrics)
    trainer.save_metrics("eval", metrics)
    trainer.log_metrics("real_exit_b1", real_exit_b1_metrics)
    trainer.save_metrics("real_exit_b1", real_exit_b1_metrics)
    _persist_threshold_policy(
        model=trainer.model,
        stage_output_dir=stage_output_dir,
        thresholds=threshold_list,
        bitwidth=bitwidth,
        calibration_metrics={"mode": "fixed_no_threshold_search"},
        validation_metrics=metrics,
        real_exit_b1_metrics=real_exit_b1_metrics,
    )
    trainer.save_model(stage_output_dir)
    result = {
        "mode": "fixed_no_threshold_search",
        "bitwidth": [int(value) for value in bitwidth],
        "thresholds": threshold_list,
        "validation_metrics": jsonable_metrics(metrics),
        "real_exit_b1_metrics": jsonable_metrics(real_exit_b1_metrics),
    }
    _atomic_write_json(Path(stage_output_dir) / "fixed_ablation_results.json", result)
    return {
        "metrics": metrics,
        "real_exit_b1_metrics": real_exit_b1_metrics,
        "thresholds": threshold_list,
    }


def main():
    parser_classes = (
        HighwayModelArguments,
        DataTrainingArguments,
        TrainingArguments,
        QuantArguments,
    )
    exp_helper = ExperimentHelper(
        parser_classes,
        "configs/imagenet/vit_large/stage3.yaml",
        pipeline_stage="stage3_mpq",
    )
    base_output_dir = exp_helper.get_base_output_dir()
    model_args, data_args, training_args, quant_args = exp_helper.get_args()
    dataset = exp_helper.prepare_data_and_processor()
    highway_config = exp_helper.prepare_highway_model_config()
    base_fp_model = exp_helper.get_highway_model(highway_config)

    if getattr(quant_args, "mpq_run_fp_sanity", True):
        sanity_test_base_fp_model(
            exp_helper=exp_helper,
            base_fp_model=base_fp_model,
            dataset=dataset,
            training_args=training_args,
        )
    else:
        logger.info("Skipping repeated FP sanity curves (quant.mpq_run_fp_sanity=False).")

    q_manager_class = get_quantizer_class(quant_args.quantization_approach)

    quantization_manager = q_manager_class(
        model=base_fp_model,
        calib_dataset=dataset.get("train"),
        quant_args=quant_args,
        device=training_args.device,
    )

    base_wbits = quant_args.w_bits if quant_args.w_bits else 4
    base_abits = quant_args.a_bits if quant_args.a_bits else 4

    layer_bank: LayerBank | None = None
    if getattr(quant_args, "use_layer_bank", False):
        if not getattr(quant_args, "layer_bank_path", None):
            raise ValueError("quant.use_layer_bank=True requires quant.layer_bank_path")
        layer_bank = LayerBank.load(
            quant_args.layer_bank_path,
            map_location="cpu",
            preferred_a_bits=int(base_abits),
        )
        bank_approach = str(layer_bank.meta.get("quantization_approach", "")).lower()
        run_approach = str(quant_args.quantization_approach).lower()
        if bank_approach and bank_approach != run_approach:
            raise ValueError(
                "LayerBank quantization_approach mismatch: "
                f"bank={bank_approach!r} vs run={run_approach!r}. "
                "Export a matching LayerBank (run `maqee export-layer-bank` with quant.quantization_approach set "
                "accordingly), "
                "or disable quant.use_layer_bank for this run."
            )
        logger.info(f"Loaded LayerBank: {quant_args.layer_bank_path} (bits={sorted(layer_bank.bits)})")

    num_layers = base_fp_model.total_layers

    configured_initial_bitwidth = getattr(quant_args, "mpq_initial_bitwidth", None)
    if configured_initial_bitwidth is None:
        next_stage_bitwidth = [base_wbits] * num_layers
    else:
        next_stage_bitwidth = _parse_layer_bits(
            configured_initial_bitwidth,
            num_layers=num_layers,
            name="quant.mpq_initial_bitwidth",
        )
    next_thresholds = model_args.threshold

    base_quant_args = copy.deepcopy(quant_args)

    teacher_model = exp_helper.prepare_teacher_model()

    stage_output_dir = os.path.join(base_output_dir, "mpq_round_0")
    os.makedirs(stage_output_dir, exist_ok=True)

    prev_recovered_state_dict: dict[str, torch.Tensor] | None = None
    prev_recovered_bitwidth: list[int] | None = None

    calib_dataset = build_calib_dataset(
        dataset=dataset,
        image_processor=exp_helper.image_processor,
        n=int(getattr(data_args, "threshold_calibration_samples", 0) or 4096),
        seed=42,
    )

    mpq_rounds = int(getattr(quant_args, "mpq_rounds", 10))
    if mpq_rounds <= 0:
        raise ValueError(f"quant.mpq_rounds must be > 0, got {mpq_rounds}")
    until_convergence = bool(getattr(quant_args, "mpq_until_convergence", False))
    skip_threshold_search = bool(getattr(quant_args, "mpq_skip_threshold_search", False))
    skip_qat = bool(getattr(quant_args, "mpq_skip_qat", False))
    if skip_threshold_search and (until_convergence or mpq_rounds != 1):
        raise ValueError(
            "quant.mpq_skip_threshold_search=True requires "
            "quant.mpq_until_convergence=False and quant.mpq_rounds=1"
        )
    if skip_qat and not skip_threshold_search:
        raise ValueError(
            "quant.mpq_skip_qat=True requires quant.mpq_skip_threshold_search=True"
        )
    start_round = int(getattr(quant_args, "mpq_start_round", 0))
    if start_round < 0 or (not until_convergence and start_round >= mpq_rounds):
        raise ValueError(
            "quant.mpq_start_round must be non-negative and less than "
            "quant.mpq_rounds unless quant.mpq_until_convergence=True; "
            f"got start_round={start_round}, mpq_rounds={mpq_rounds}, "
            f"until_convergence={until_convergence}"
        )

    # Resume in the checkpoint directory even if the run date has changed.
    configured_current_checkpoint = getattr(
        quant_args, "mpq_resume_current_round_checkpoint", None
    )
    if configured_current_checkpoint:
        configured_checkpoint_path = Path(str(configured_current_checkpoint)).resolve()
        stage_output_dir = str(configured_checkpoint_path.parent)
        base_output_dir = str(configured_checkpoint_path.parent.parent)
        training_args.resume_from_checkpoint = str(configured_checkpoint_path)
        logger.info(
            "Pinned MPQ current-stage output to explicit checkpoint parent: {}",
            stage_output_dir,
        )

    seen_bitwidths: dict[tuple[int, ...], int] = {}

    target_acc = float(getattr(model_args, "target_acc", 0.0))
    best: dict | None = None
    all_candidates: list[dict] = []

    if start_round > 0:
        previous_stage_dir = getattr(
            quant_args, "mpq_resume_previous_round_dir", None
        )
        resume_bitwidth = getattr(
            quant_args, "mpq_resume_round_bitwidth", None
        )
        if not previous_stage_dir or resume_bitwidth is None:
            raise ValueError(
                "Resuming an MPQ round requires quant.mpq_resume_previous_round_dir "
                "and quant.mpq_resume_round_bitwidth."
            )
        if isinstance(resume_bitwidth, str):
            next_stage_bitwidth = [int(x.strip()) for x in resume_bitwidth.split(",") if x.strip()]
        else:
            next_stage_bitwidth = [int(x) for x in resume_bitwidth]
        if len(next_stage_bitwidth) != num_layers:
            raise ValueError(
                f"quant.mpq_resume_round_bitwidth has {len(next_stage_bitwidth)} entries; expected {num_layers}."
            )

        previous_stage_dir = str(previous_stage_dir)
        previous_model_path = os.path.join(previous_stage_dir, "model.safetensors")
        if not os.path.isfile(previous_model_path):
            raise FileNotFoundError(f"Previous MPQ stage model not found: {previous_model_path}")
        prev_recovered_state_dict = exp_helper.load_ckpt(previous_model_path)

        allocation_only_checkpoint = getattr(
            quant_args, "mpq_allocation_only_checkpoint", None
        )
        if allocation_only_checkpoint:
            # Use the previous layout to construct modules before loading the current state.
            prev_recovered_bitwidth = [int(base_wbits)] * num_layers
            next_thresholds = model_args.threshold
        else:
            summary_path = os.path.join(base_output_dir, "mpq_best_selection.json")
            if not os.path.isfile(summary_path):
                raise FileNotFoundError(f"MPQ resume summary not found: {summary_path}")
            with open(summary_path) as f:
                previous_summary = json.load(f)
            all_candidates = list(previous_summary.get("candidates", []))
            previous_candidates = [
                c for c in all_candidates if _candidate_round(c) == start_round - 1
            ]
            if not previous_candidates:
                raise ValueError(f"MPQ resume summary has no candidate for round {start_round - 1}.")
            previous_candidate = previous_candidates[-1]
            prev_recovered_bitwidth = [int(x) for x in previous_candidate["bitwidth"]]
            next_thresholds = [float(x) for x in previous_candidate.get("thresholds", [])]
            if not next_thresholds:
                next_thresholds = model_args.threshold

            for candidate in all_candidates:
                candidate_bits = tuple(int(x) for x in candidate.get("bitwidth", []))
                if candidate_bits:
                    seen_bitwidths[candidate_bits] = _candidate_round(candidate)
                acc = candidate.get("acc")
                bops = candidate.get("bops")
                if acc is not None and bops is not None and float(acc) >= target_acc:
                    if best is None or float(bops) < float(best["bops"]):
                        best = candidate

        if not configured_current_checkpoint:
            stage_output_dir = os.path.join(
                base_output_dir,
                f"mpq_round_{start_round}_{str(next_stage_bitwidth)}",
            )
            os.makedirs(stage_output_dir, exist_ok=True)
        # Optimizer state is specific to a single allocation.
        training_args.resume_from_checkpoint = configured_current_checkpoint
        logger.info(
            "Resuming MPQ at round {} with bitwidth={} from previous round {}.",
            start_round,
            next_stage_bitwidth,
            previous_stage_dir,
        )

    round_indices = count(start_round) if until_convergence else range(start_round, mpq_rounds)
    for i in round_indices:
        logger.info(f"--- Starting MPQ Round {i} ---")
        training_args.output_dir = stage_output_dir

        current_bw_key = tuple(int(x) for x in next_stage_bitwidth)
        if current_bw_key not in seen_bitwidths:
            seen_bitwidths[current_bw_key] = i

        next_stage_bops_config = create_bops_config_from_model(
            base_fp_model,
            w_bits=next_stage_bitwidth,
            a_bits=base_abits,
            image_processor=exp_helper.image_processor,
        )
        proc = exp_helper.image_processor
        logger.info(
            "[BOPs] Using image_size={} (processor={} size={} crop_size={})",
            getattr(next_stage_bops_config, "image_size", None),
            type(proc).__name__ if proc is not None else None,
            getattr(proc, "size", None) if proc is not None else None,
            getattr(proc, "crop_size", None) if proc is not None else None,
        )

        current_stage_quant_args = copy.deepcopy(base_quant_args)
        current_stage_quant_args.w_precision_distribution = str(next_stage_bitwidth)[1:-1]
        current_stage_quant_args.mpq = True
        current_stage_quant_args.w_bits = max(int(x) for x in next_stage_bitwidth)

        # Exact resume bypasses ERQ. A new allocation requires fresh calibration.
        explicit_resume = configured_current_checkpoint if i == start_round else None
        if explicit_resume is None and i == start_round:
            explicit_resume = training_args.resume_from_checkpoint
        trainer_checkpoint = resolve_mpq_trainer_checkpoint(
            stage_output_dir=stage_output_dir,
            expected_round=i,
            expected_w_bits=list(next_stage_bitwidth),
            explicit_checkpoint=explicit_resume,
        )
        write_mpq_stage_manifest(
            stage_output_dir=stage_output_dir,
            round_index=i,
            w_bits=list(next_stage_bitwidth),
            a_bits=int(base_abits),
            quantization_approach=str(quant_args.quantization_approach),
        )

        checkpoint_source = None
        checkpoint_w_bits, checkpoint_a_bits = quant_args.get_checkpoint_bits()
        if trainer_checkpoint is not None:
            checkpoint_model_path = os.path.join(trainer_checkpoint, "model.safetensors")
            checkpoint_source = MpqCheckpointSource(
                state_dict=exp_helper.load_ckpt(checkpoint_model_path),
                path=trainer_checkpoint,
                purpose="trainer_resume",
            )
            training_args.resume_from_checkpoint = trainer_checkpoint
        if (
            checkpoint_source is None
            and layer_bank is None
            and quant_args.quantized_model_ckpt is not None
            and i == 0
            and (
                checkpoint_w_bits != quant_args.w_bits
                or checkpoint_a_bits != quant_args.a_bits
            )
        ):
            raise ValueError(
                "Stage 3 checkpoint precision does not match the initial MPQ allocation: "
                f"checkpoint=W{checkpoint_w_bits}A{checkpoint_a_bits}, "
                f"requested=W{quant_args.w_bits}A{quant_args.a_bits}. "
                "Re-quantize it explicitly in Stage2, or start Stage3 from the FP anchor."
            )
        if checkpoint_source is None and (
            layer_bank is None
            and quant_args.quantized_model_ckpt is not None
            and checkpoint_w_bits == quant_args.w_bits
            and checkpoint_a_bits == quant_args.a_bits
            and i == 0
        ):
            checkpoint_source = MpqCheckpointSource(
                state_dict=exp_helper.load_ckpt(quant_args.quantized_model_ckpt),
                path=str(quant_args.quantized_model_ckpt),
                purpose="quantized_init",
            )
            training_args.resume_from_checkpoint = None
        elif checkpoint_source is None:
            training_args.resume_from_checkpoint = None

        next_stage_model = materialize_mpq_stage(
            base_fp_model=base_fp_model,
            quantization_manager=quantization_manager,
            current_stage_quant_args=current_stage_quant_args,
            stage_output_dir=stage_output_dir,
            training_args=training_args,
            quant_args=quant_args,
            next_stage_bitwidth=list(next_stage_bitwidth),
            layer_bank=layer_bank,
            warm_start=MpqWarmStart(
                state_dict=prev_recovered_state_dict,
                bitwidth=prev_recovered_bitwidth,
            ),
            checkpoint_source=checkpoint_source,
        )
        next_stage_model = next_stage_model.to(training_args.device)
        next_stage_model.exit_threshold = next_thresholds

        trainer = exp_helper.setup_highwaytrainer(model=next_stage_model, dataset=dataset)
        trainer.bops_config = next_stage_bops_config
        if i == 0:
            exp_helper.teacher_sanity_test(trainer=trainer, teacher_model=teacher_model, max_batches=2)

        allocation_only_checkpoint = getattr(
            quant_args, "mpq_allocation_only_checkpoint", None
        )
        if allocation_only_checkpoint:
            diagnostic_state = exp_helper.load_ckpt(str(allocation_only_checkpoint))
            diagnostic_state = {
                key: value
                for key, value in diagnostic_state.items()
                if not key.startswith("teacher_model.")
            }
            incompatible = trainer.model.load_state_dict(diagnostic_state, strict=False)
            if incompatible.unexpected_keys:
                raise ValueError(
                    "Unexpected keys in allocation-only checkpoint: "
                    f"{incompatible.unexpected_keys[:20]}"
                )
            if incompatible.missing_keys:
                raise ValueError(
                    "Missing keys in allocation-only checkpoint: "
                    f"{incompatible.missing_keys[:20]}"
                )
            logger.info(
                "Loaded allocation-only checkpoint: {}", allocation_only_checkpoint
            )
        trainer.model.set_teacher_model(teacher_model)

        assert_quant_is_enabled_when_expected(model=trainer.model, use_layer_bank=layer_bank is not None)
        dump_model_architecture(
            output_dir=stage_output_dir,
            model=trainer.model,
            bitwidth_distribution=list(next_stage_bitwidth),
            thresholds=trainer.model.exit_threshold,
            use_layer_bank=layer_bank is not None,
        )

        health_min_acc = getattr(quant_args, "mpq_pretrain_health_min_acc", None)
        if health_min_acc is not None:
            eval_dataset = (
                dataset.get("validation")
                if dataset.get("validation") is not None
                else trainer.eval_dataset
            )
            if eval_dataset is None:
                raise ValueError("Pre-train full-depth health gate requires a validation dataset.")
            original_posthoc = bool(
                getattr(trainer.model, "_posthoc_eval_enabled", False)
            )
            trainer.model._posthoc_eval_enabled = False
            try:
                with trainer.model.early_exit_disabled():
                    health_metrics = trainer.evaluate(eval_dataset=eval_dataset)
            finally:
                trainer.model._posthoc_eval_enabled = original_posthoc
            health_acc = extract_eval_accuracy(health_metrics)
            health_payload = {
                "minimum_accuracy": float(health_min_acc),
                "accuracy": None if health_acc is None else float(health_acc),
                "metrics": jsonable_metrics(health_metrics),
            }
            _atomic_write_json(
                Path(stage_output_dir) / "pretrain_health_results.json",
                health_payload,
            )
            logger.info(
                "Pre-train full-depth health gate: accuracy={} minimum={:.4f}.",
                health_acc,
                float(health_min_acc),
            )
            if health_acc is None or float(health_acc) < float(health_min_acc):
                raise RuntimeError(
                    "Pre-train full-depth health gate failed: "
                    f"accuracy={health_acc}, minimum={float(health_min_acc):.4f}"
                )

        if allocation_only_checkpoint:
            search_strategy = SearchStrategy(trainer, quant_args=quant_args)
            sqnr = search_strategy.evaluate_layerwise_sqnr(calib_dataset)
            optimized_thresholds, pgrs, risk_ratios, qid_scores = (
                search_strategy.search_optimize_thresholds(
                    calib_dataset, sqnr, target_acc=model_args.target_acc
                )
            )
            trainer.model.exit_threshold = optimized_thresholds
            allocation = search_strategy.search_optimize_bits_dp(
                calib_dataset,
                sqnr,
                next_stage_bitwidth,
                pgrs,
                risk_ratios,
                qid_scores,
                min_bits=int(getattr(quant_args, "mpq_bits_min_bits", 3)),
                max_bits=int(getattr(quant_args, "mpq_bits_max_bits", 6)),
            )
            result = {
                "checkpoint": str(allocation_only_checkpoint),
                "source_bitwidth": [int(x) for x in next_stage_bitwidth],
                "thresholds": [float(x) for x in optimized_thresholds.detach().cpu()],
                "allocation": [int(x) for x in allocation],
                "sqnr": jsonable_metrics(sqnr),
                "risk_ratios": [
                    float(x) for x in torch.as_tensor(risk_ratios).detach().cpu()
                ],
                "qid_scores": jsonable_metrics(qid_scores),
            }
            result_path = os.path.join(stage_output_dir, "allocation_retest.json")
            with open(result_path, "w", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2)
            logger.info("Allocation-only retest complete: {}", result_path)
            return

        if skip_qat:
            logger.info("Skipping QAT; evaluating freshly materialized ERQ allocation.")
        else:
            trainer.model.train()
            try:
                run_train_with_optional_profiler(
                    exp_helper,
                    trainer,
                    output_dir=stage_output_dir,
                )
                logger.info("Fine-tuning finished.")
            except KeyboardInterrupt:
                logger.info("Training interrupted.")
            finally:
                # Release persistent training workers before starting evaluation.
                trainer.release_dataloader_workers()
                gc.collect()
            training_args.resume_from_checkpoint = None

        if skip_threshold_search:
            eval_dataset = dataset.get("validation") if dataset.get("validation") is not None else trainer.eval_dataset
            if eval_dataset is None:
                raise ValueError("Fixed-threshold ablation requires a validation dataset.")
            fixed_result = _evaluate_fixed_threshold_stage(
                trainer=trainer,
                eval_dataset=eval_dataset,
                stage_output_dir=stage_output_dir,
                bitwidth=list(next_stage_bitwidth),
                thresholds=next_thresholds,
            )
            fixed_metrics = fixed_result["metrics"]
            acc = extract_eval_accuracy(fixed_metrics)
            bops = extract_eval_bops(fixed_metrics)
            candidate = {
                "round": int(i),
                "output_dir": str(stage_output_dir),
                "bitwidth": [int(value) for value in next_stage_bitwidth],
                "thresholds": fixed_result["thresholds"],
                "acc": None if acc is None else float(acc),
                "bops": None if bops is None else float(bops),
                "metrics": jsonable_metrics(fixed_metrics),
                "real_exit_b1_metrics": jsonable_metrics(fixed_result["real_exit_b1_metrics"]),
            }
            all_candidates.append(candidate)
            if acc is not None and bops is not None and acc >= target_acc:
                best = candidate
            logger.info(
                "Fixed-allocation ablation finished without threshold search: bits={} acc={} bops={}",
                next_stage_bitwidth,
                acc,
                bops,
            )
            del trainer
            del next_stage_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            break

        curve_pre_threshold = simulate_curve_in_memory(trainer)
        before_threshold_data = collect_visualization_data(
            trainer=trainer,
            stage_name=f"mpq_round_{i}_threshold",
            sqnr_metrics=None,
            simulation_results=curve_pre_threshold,
            bitwidth_distribution=list(next_stage_bitwidth),
            target_accuracy=model_args.target_acc,
            phase="pre_threshold",
        )

        trainer.log_metrics("train", {"default_acc": getattr(trainer, "default_exit_acc", 0.0)})

        search_strategy = SearchStrategy(trainer, quant_args=quant_args)
        sqnr = search_strategy.evaluate_layerwise_sqnr(calib_dataset)
        optimized_thresholds, pgrs, risk_ratios, qid_scores = search_strategy.search_optimize_thresholds(
            calib_dataset, sqnr, target_acc=model_args.target_acc
        )
        logger.info(f"Optimized thresholds: {optimized_thresholds}")
        trainer.model.exit_threshold = optimized_thresholds

        eval_dataset = dataset.get("validation") if dataset.get("validation") is not None else trainer.eval_dataset
        if eval_dataset is None:
            raise ValueError(
                "No eval dataset found for post-threshold evaluation (expected 'validation' or trainer.eval_dataset)."
            )
        _metrics_post_threshold = trainer.evaluate(eval_dataset=eval_dataset)
        real_exit_b1_metrics = _evaluate_real_exit_batch1(trainer, eval_dataset)

        acc = extract_eval_accuracy(_metrics_post_threshold)
        bops = extract_eval_bops(_metrics_post_threshold)
        if bops is None:
            # Use calibration BOPs if validation omits them.
            selected_metrics = getattr(search_strategy, "selected_threshold_metrics", {})
            selected_bops = selected_metrics.get("bops")
            if selected_bops is not None:
                bops = float(selected_bops)
                logger.info("Using direct-search mean BOPs for MPQ candidate selection: {:.3e}", bops)

        thr = optimized_thresholds
        if isinstance(thr, torch.Tensor):
            thr_list = [float(x) for x in thr.detach().cpu().tolist()]
        else:
            try:
                thr_list = [float(x) for x in thr]
            except Exception:
                thr_list = []

        candidate = {
            "round": int(i),
            "output_dir": str(stage_output_dir),
            "bitwidth": [int(x) for x in next_stage_bitwidth],
            "thresholds": thr_list,
            "acc": None if acc is None else float(acc),
            "bops": None if bops is None else float(bops),
            "metrics": jsonable_metrics(_metrics_post_threshold),
            "real_exit_b1_metrics": jsonable_metrics(real_exit_b1_metrics),
        }
        all_candidates.append(candidate)

        if acc is not None and bops is not None and acc >= target_acc:
            if best is None or float(bops) < float(best["bops"]):
                best = candidate

        curve_post_threshold = simulate_curve_in_memory(
            trainer,
            threshold_candidates=getattr(search_strategy, "threshold_scan_candidates", None),
        )
        sqnr_formatted = sqnr if isinstance(sqnr, dict) else None
        generate_quant_report(
            trainer=trainer,
            output_dir=stage_output_dir,
            stage_name=f"mpq_round_{i}_threshold",
            sqnr_metrics=sqnr_formatted,
            simulation_results=curve_post_threshold,
            bitwidth_distribution=list(next_stage_bitwidth),
            target_accuracy=model_args.target_acc,
            phase="threshold_compare",
            before_train_data=before_threshold_data,
        )
        trainer.log_metrics("eval", _metrics_post_threshold)
        trainer.save_metrics("eval", _metrics_post_threshold)
        trainer.log_metrics("real_exit_b1", real_exit_b1_metrics)
        trainer.save_metrics("real_exit_b1", real_exit_b1_metrics)
        _persist_threshold_policy(
            model=trainer.model,
            stage_output_dir=stage_output_dir,
            thresholds=thr_list,
            bitwidth=list(next_stage_bitwidth),
            calibration_metrics=getattr(search_strategy, "selected_threshold_metrics", {}),
            validation_metrics=_metrics_post_threshold,
            real_exit_b1_metrics=real_exit_b1_metrics,
        )
        trainer.save_model(stage_output_dir)

        # Keep the recovered state on CPU for the next allocation.
        prev_recovered_state_dict = {k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}
        prev_recovered_bitwidth = list(next_stage_bitwidth)

        current_bitwidth = next_stage_bitwidth
        next_stage_bitwidth = search_strategy.search_optimize_bits_dp(
            calib_dataset,
            sqnr,
            current_bitwidth,
            pgrs,
            risk_ratios,
            qid_scores,
            min_bits=int(getattr(quant_args, "mpq_bits_min_bits", 3)),
            max_bits=int(getattr(quant_args, "mpq_bits_max_bits", 6)),
        )
        logger.info(f"Next bitwidth: {next_stage_bitwidth}")

        next_bw_key = tuple(int(x) for x in next_stage_bitwidth)
        if next_bw_key in seen_bitwidths:
            logger.info(
                "Bitwidth distribution repeated (cycle detected): first_seen_round={} current_round={} -> stopping search.",
                seen_bitwidths[next_bw_key],
                i,
            )
            break

        if not until_convergence and i + 1 >= mpq_rounds:
            break

        stage_output_dir = os.path.join(base_output_dir, f"mpq_round_{i + 1}_{str(next_stage_bitwidth)}")
        os.makedirs(stage_output_dir, exist_ok=True)

        next_thresholds = optimized_thresholds

        del search_strategy
        del trainer
        del next_stage_model
        del curve_pre_threshold
        del curve_post_threshold
        del before_threshold_data
        del sqnr
        del optimized_thresholds, pgrs, risk_ratios, qid_scores
        del _metrics_post_threshold
        del real_exit_b1_metrics
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if best is None:
        valid = [c for c in all_candidates if c.get("acc") is not None and c.get("bops") is not None]
        if not valid:
            raise RuntimeError("No valid MPQ candidates recorded (missing acc/bops).")
        best = min(
            valid,
            key=lambda c: (
                abs(float(c["acc"]) - target_acc),
                float(c["bops"]),
            ),
        )
        logger.warning(
            "No round met target_acc={:.4f}; selected closest acc instead: round={} acc={:.4f} bops={:.3e}",
            target_acc,
            _candidate_round(best),
            float(best["acc"]),
            float(best["bops"]),
        )
    else:
        logger.info(
            "Selected best MPQ round meeting target_acc={:.4f}: round={} acc={:.4f} bops={:.3e}",
            target_acc,
            _candidate_round(best),
            float(best["acc"]),
            float(best["bops"]),
        )

    summary = {
        "target_acc": target_acc,
        "selected": best,
        "num_rounds_ran": len(all_candidates),
        "candidates": all_candidates,
    }
    summary_path = os.path.join(base_output_dir, "mpq_best_selection.json")
    _atomic_write_json(summary_path, summary)
    logger.info(f"Wrote MPQ best selection summary: {summary_path}")
    deployment_manifest = _finalize_deployment_selection(
        base_output_dir=base_output_dir,
        best=best,
        target_acc=target_acc,
    )
    logger.info(
        "Finalized deployable MPQ selection: checkpoint={} thresholds={}",
        deployment_manifest["checkpoint"],
        deployment_manifest["thresholds"],
    )


if __name__ == "__main__":
    main()
