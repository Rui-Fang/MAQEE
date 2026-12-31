from __future__ import annotations

import copy
import json
import os
from bisect import bisect_left
from pathlib import Path

import pandas as pd
import torch
from loguru import logger
from torch.utils.data import DataLoader

from data.transforms import get_transforms, transforms_warpper
from maqee.config.arguments import DataTrainingArguments, HighwayModelArguments, QuantArguments, TrainingArguments
from maqee.quant import disable_fast_infer, enable_fast_infer, get_quantizer_class
from maqee.quant.stage_transition import materialize_spq_stage
from maqee.training import ExperimentHelper
from quantization.quee import (
    ClusteredErrorTargets,
    QuEEPath,
    QuEEPredictorBank,
    QuEERouter,
    enumerate_quee_paths,
    path_costs,
)
from trainer.bops import compute_bops, create_bops_config_from_model
from utils.metrics import plot_curve


def _evaluation_transform(exp_helper, data_args):
    transform = get_transforms(
        exp_helper.image_processor,
        is_train=False,
        resize_size_override=getattr(data_args, "image_resize_size", None),
        crop_size_override=getattr(data_args, "image_crop_size", None),
    )
    return transforms_warpper(transform)


def _block_end_layers(model) -> list[int]:
    ends = sorted(int(layer) for layer in model.position_exits)
    total_layers = int(model.total_layers)
    if not ends or ends[-1] >= total_layers:
        raise ValueError("QuEE requires intermediate exits strictly before the final layer")
    return [*ends, total_layers]


def _layer_distribution(path: QuEEPath, block_ends: list[int]) -> list[int]:
    result = []
    for layer in range(1, block_ends[-1] + 1):
        block_index = bisect_left(block_ends, layer)
        result.append(path.bits[min(block_index, path.exit_block - 1)])
    return result


def _vit_block_flops(model, block_ends: list[int]) -> list[float]:
    config = model.config
    image_size = int(config.image_size[0] if isinstance(config.image_size, (tuple, list)) else config.image_size)
    patch_size = int(config.patch_size[0] if isinstance(config.patch_size, (tuple, list)) else config.patch_size)
    sequence = (image_size // patch_size) ** 2 + 1
    hidden = int(config.hidden_size)
    intermediate = int(config.intermediate_size)
    classes = int(config.num_labels)
    layer_macs = (
        sequence * hidden * (3 * hidden)
        + 2 * sequence * sequence * hidden
        + sequence * hidden * hidden
        + 2 * sequence * hidden * intermediate
    )
    result = []
    previous = 0
    for end in block_ends:
        block_macs = (end - previous) * layer_macs + hidden * classes
        result.append(float(block_macs))
        previous = end
    return result


def _vit_fixed_bitops(model) -> float:
    """ERQ leaves ViT patch embedding in FP32, so its cost is path-independent."""
    config = model.config
    image_size = int(config.image_size[0] if isinstance(config.image_size, (tuple, list)) else config.image_size)
    patch_size = int(config.patch_size[0] if isinstance(config.patch_size, (tuple, list)) else config.patch_size)
    embedding_macs = (
        (image_size // patch_size) ** 2 * int(config.hidden_size) * int(config.num_channels) * patch_size**2
    )
    return float(embedding_macs * 32)


def _maqee_path_bops(model, paths: list[QuEEPath], block_ends: list[int], image_processor) -> torch.Tensor:
    """Use MAQEE's canonical per-layer/exit-head BOPs accounting for every path."""
    values = []
    for path in paths:
        distribution = _layer_distribution(path, block_ends)
        config = create_bops_config_from_model(
            model,
            w_bits=distribution,
            a_bits=distribution,
            image_processor=image_processor,
        )
        for head_index, head_config in enumerate(config.exit_head_configs):
            bit = path.bits[min(head_index, path.exit_block - 1)]
            head_config["bits"] = (bit, bit)
        final_bit = path.bits[-1]
        config.final_classifier_bits = (final_bit, final_bit)
        exit_layer = block_ends[path.exit_block - 1]
        values.append(
            compute_bops(
                model,
                config,
                {exit_layer: 1},
                is_early_exit_model=True,
            )["avg_bops_per_sample"]
        )
    return torch.tensor(values, dtype=torch.float64)


@torch.inference_mode()
def _collect_probabilities(
    model,
    path: QuEEPath,
    dataset,
    *,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=model.get_collate_fn(),
        persistent_workers=workers > 0,
    )
    model.to(device).eval()
    model.exit_threshold = 10.0
    probabilities = []
    labels = []
    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        outputs = model(pixel_values=pixel_values, return_exit_outputs=True)
        if path.exit_block <= len(outputs.exit_outputs.all_highway_logits):
            logits = outputs.exit_outputs.all_highway_logits[path.exit_block - 1]
        else:
            logits = outputs.logits[0] if isinstance(outputs.logits, (tuple, list)) else outputs.logits
        probabilities.append(torch.softmax(logits.float(), dim=-1).to(torch.float16).cpu())
        labels.append(batch["labels"].view(-1).cpu())
    return torch.cat(probabilities), torch.cat(labels)


def _materialize_path(
    *,
    base_fp_model,
    calibration_dataset,
    path: QuEEPath,
    block_ends: list[int],
    quant_args,
    training_args,
    output_dir: Path,
):
    stage_args = copy.deepcopy(quant_args)
    distribution = _layer_distribution(path, block_ends)
    stage_args.w_bits = int(path.bits[-1])
    stage_args.a_bits = int(path.bits[-1])
    stage_args.mpq = True
    stage_args.w_precision_distribution = ",".join(map(str, distribution))
    stage_args.a_precision_distribution = ",".join(map(str, distribution))
    manager_cls = get_quantizer_class(stage_args.quantization_approach)
    manager = manager_cls(
        model=base_fp_model,
        calib_dataset=calibration_dataset,
        quant_args=stage_args,
        device=training_args.device,
    )
    return materialize_spq_stage(
        base_fp_model=base_fp_model,
        quantization_manager=manager,
        stage_quant_args=stage_args,
        stage_output_dir=str(output_dir / "quantization" / "-".join(map(str, path.bits))),
    )


def _load_or_collect_path(
    *,
    path: QuEEPath,
    base_fp_model,
    calibration_dataset,
    fit_dataset,
    eval_dataset,
    block_ends,
    quant_args,
    training_args,
    output_dir,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cache_path = output_dir / "path_cache" / ("path_" + "-".join(map(str, path.bits)) + ".pt")
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if tuple(payload.get("path", ())) != path.bits:
            raise RuntimeError(f"QuEE cache path metadata does not match {path.bits}: {cache_path}")
        return (
            payload["fit_probabilities"],
            payload["fit_labels"],
            payload["eval_probabilities"],
            payload["eval_labels"],
        )

    model = _materialize_path(
        base_fp_model=base_fp_model,
        calibration_dataset=calibration_dataset,
        path=path,
        block_ends=block_ends,
        quant_args=quant_args,
        training_args=training_args,
        output_dir=output_dir,
    )
    device = torch.device(training_args.device)
    enable_fast_infer(model, device, offload_fp_weight=False)
    fit_probabilities, fit_labels = _collect_probabilities(
        model,
        path,
        fit_dataset,
        batch_size=int(training_args.per_device_eval_batch_size),
        workers=int(training_args.dataloader_num_workers),
        device=device,
    )
    eval_probabilities, eval_labels = _collect_probabilities(
        model,
        path,
        eval_dataset,
        batch_size=int(training_args.per_device_eval_batch_size),
        workers=int(training_args.dataloader_num_workers),
        device=device,
    )
    disable_fast_infer(model, device)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_cache_path = cache_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "path": path.bits,
            "fit_probabilities": fit_probabilities,
            "fit_labels": fit_labels,
            "eval_probabilities": eval_probabilities,
            "eval_labels": eval_labels,
        },
        temporary_cache_path,
    )
    os.replace(temporary_cache_path, cache_path)
    del model
    torch.cuda.empty_cache()
    return fit_probabilities, fit_labels, eval_probabilities, eval_labels


def main():
    parser_classes = (HighwayModelArguments, DataTrainingArguments, TrainingArguments, QuantArguments)
    exp_helper = ExperimentHelper(parser_classes, "configs/cifar/vit/quee.yaml", pipeline_stage="quee")
    model_args, data_args, training_args, quant_args = exp_helper.get_args()
    if data_args.dataset_name.lower() != "cifar100" or model_args.backbone.lower() != "vit":
        raise ValueError("This QuEE configuration requires ViT on CIFAR-100")
    if not quant_args.quee_enabled:
        raise ValueError("Set quant.quee_enabled=true")
    if quant_args.quantization_approach.lower() != "erq":
        raise ValueError("QuEE currently uses MAQEE's ERQ post-training fake-quant backend")

    output_dir = Path(exp_helper.get_base_output_dir())
    dataset = exp_helper.prepare_data_and_processor()
    config = exp_helper.prepare_highway_model_config()
    base_fp_model = exp_helper.get_highway_model(config).eval()
    block_ends = _block_end_layers(base_fp_model)
    bit_levels = [int(value) for value in quant_args.quee_bit_levels.split(",")]
    paths = enumerate_quee_paths(
        bit_levels,
        len(block_ends),
        max_paths=int(quant_args.quee_max_paths),
        seed=int(training_args.seed),
    )
    logger.info("QuEE will evaluate {} valid non-increasing quantization paths", len(paths))

    required_fit_samples = int(quant_args.quee_cluster_samples) + int(quant_args.quee_predictor_train_samples)
    train_dataset = dataset["train"]
    if not hasattr(train_dataset, "select") or len(train_dataset) < required_fit_samples:
        raise ValueError(f"QuEE requires at least {required_fit_samples} indexable training samples")
    generator = torch.Generator().manual_seed(int(training_args.seed))
    indices = torch.randperm(len(train_dataset), generator=generator)[:required_fit_samples].tolist()
    fit_dataset = train_dataset.select(indices).with_transform(_evaluation_transform(exp_helper, data_args))
    eval_dataset = dataset["validation"]
    calibration_dataset = fit_dataset.select(range(int(quant_args.quee_cluster_samples)))

    fit_by_path = []
    eval_by_path = []
    fit_labels = None
    eval_labels = None
    for path_index, path in enumerate(paths):
        logger.info("Collecting QuEE path {}/{}: {}", path_index + 1, len(paths), path.bits)
        fit_probs, current_fit_labels, eval_probs, current_eval_labels = _load_or_collect_path(
            path=path,
            base_fp_model=base_fp_model,
            calibration_dataset=calibration_dataset,
            fit_dataset=fit_dataset,
            eval_dataset=eval_dataset,
            block_ends=block_ends,
            quant_args=quant_args,
            training_args=training_args,
            output_dir=output_dir,
        )
        if fit_labels is not None and not torch.equal(fit_labels, current_fit_labels):
            raise RuntimeError("QuEE fit sample order changed between quantization paths")
        if eval_labels is not None and not torch.equal(eval_labels, current_eval_labels):
            raise RuntimeError("QuEE eval sample order changed between quantization paths")
        fit_labels, eval_labels = current_fit_labels, current_eval_labels
        fit_by_path.append(fit_probs)
        eval_by_path.append(eval_probs)

    fit_probabilities = torch.stack(fit_by_path, dim=1).float()
    eval_probabilities = torch.stack(eval_by_path, dim=1).float()
    cluster_count = int(quant_args.quee_cluster_samples)
    clustered = ClusteredErrorTargets.fit(
        fit_probabilities[:cluster_count].to(training_args.device),
        fit_labels[:cluster_count].to(training_args.device),
        num_clusters=int(quant_args.quee_num_clusters),
        n_init=int(quant_args.quee_kmeans_n_init),
        max_iter=int(quant_args.quee_kmeans_max_iter),
        seed=int(training_args.seed),
    )
    predictor_probabilities = fit_probabilities[cluster_count:]
    predictor_targets = clustered.targets(predictor_probabilities)
    predictors = QuEEPredictorBank(
        num_classes=fit_probabilities.shape[-1],
        num_blocks=len(block_ends),
        embedding_dim=int(quant_args.quee_path_embedding_dim),
        hidden_dim=int(quant_args.quee_hidden_dim),
    )
    predictor_losses = predictors.fit_predictors(
        predictor_probabilities,
        predictor_targets,
        paths,
        epochs=int(quant_args.quee_predictor_epochs),
        batch_size=int(training_args.per_device_train_batch_size),
        learning_rate=float(quant_args.quee_predictor_lr),
        weight_decay=float(quant_args.quee_predictor_weight_decay),
        validation_fraction=float(quant_args.quee_predictor_validation_fraction),
        early_stopping_patience=int(quant_args.quee_predictor_early_stopping_patience),
        seed=int(training_args.seed),
        device=training_args.device,
    )
    eval_predictor_targets = clustered.targets(eval_probabilities)
    predictor_test_rmses = predictors.evaluate_predictors(
        eval_probabilities,
        eval_predictor_targets,
        paths,
        batch_size=int(training_args.per_device_eval_batch_size),
        device=training_args.device,
    )
    logger.info("QuEE predictor test RMSE by gate: {}", predictor_test_rmses)

    block_flops = _vit_block_flops(base_fp_model, block_ends)
    fixed_bitops = _vit_fixed_bitops(base_fp_model)
    maximum_path_bitops = fixed_bitops + sum(block_flops) * max(bit_levels)
    bops = _maqee_path_bops(base_fp_model, paths, block_ends, exp_helper.image_processor)
    maximum_path_bops = float(bops.max())
    costs = path_costs(
        paths,
        block_flops,
        maximum_bit=max(bit_levels),
        fixed_bitops=fixed_bitops,
    )
    router = QuEERouter(paths, predictors, costs)
    static_rows = []
    for path_index, path in enumerate(paths):
        static_accuracy = float((eval_probabilities[:, path_index].argmax(dim=1) == eval_labels).float().mean())
        static_rows.append(
            {
                "path": "-".join(map(str, path.bits)),
                "exit_block": path.exit_block,
                "accuracy": static_accuracy,
                "average_bitops": float(costs[path_index]) * maximum_path_bitops,
                "normalized_bitops": float(costs[path_index]),
                "average_bops": float(bops[path_index]),
                "normalized_bops": float(bops[path_index] / maximum_path_bops),
                "average_block_bits": sum(path.bits) / path.exit_block,
                "mac_weighted_bits": sum(
                    block_flops[index] * bit for index, bit in enumerate(path.bits)
                )
                / sum(block_flops[: path.exit_block]),
                "bops_equivalent_bits": (
                    sum(block_flops[index] * bit**2 for index, bit in enumerate(path.bits))
                    / sum(block_flops[: path.exit_block])
                )
                ** 0.5,
            }
        )
    pd.DataFrame(static_rows).to_csv(output_dir / "static_path_metrics.csv", index=False)

    rows = []
    for cost_importance in [float(value) for value in quant_args.quee_cost_lambdas.split(",")]:
        routed = router.route(
            eval_probabilities,
            cost_importance=cost_importance,
            device=training_args.device,
        )
        accuracy = float((routed["prediction"] == eval_labels).float().mean())
        selected = routed["selected_path"]
        average_bops = float(bops[selected].mean())
        selected_paths = [paths[index] for index in selected.tolist()]
        average_block_bits = sum(sum(path.bits) / path.exit_block for path in selected_paths) / len(selected_paths)
        mac_weighted_bits = sum(
            sum(block_flops[index] * bit for index, bit in enumerate(path.bits)) for path in selected_paths
        ) / sum(sum(block_flops[: path.exit_block]) for path in selected_paths)
        bops_equivalent_bits = (
            sum(
                sum(block_flops[index] * bit**2 for index, bit in enumerate(path.bits))
                for path in selected_paths
            )
            / sum(sum(block_flops[: path.exit_block]) for path in selected_paths)
        ) ** 0.5
        path_histogram = {
            "-".join(map(str, paths[path_index].bits)): int((selected == path_index).sum())
            for path_index in range(len(paths))
            if bool((selected == path_index).any())
        }
        rows.append(
            {
                "lambda": cost_importance,
                "accuracy": accuracy,
                "average_bitops": routed["average_cost"] * maximum_path_bitops,
                "normalized_bitops": routed["average_cost"],
                "average_bops": average_bops,
                "normalized_bops": average_bops / maximum_path_bops,
                "average_block_bits": average_block_bits,
                "mac_weighted_bits": mac_weighted_bits,
                "bops_equivalent_bits": bops_equivalent_bits,
                "average_exit_block": routed["average_exit_block"],
                "path_histogram": json.dumps(path_histogram, sort_keys=True),
            }
        )
    frame = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["accuracy", "normalized_bitops"])
        .sort_values("normalized_bitops")
        .reset_index(drop=True)
    )
    frame.to_csv(output_dir / "eval.csv", index=False)
    plot_curve(
        x_values=frame.average_bitops,
        y_values=frame.accuracy,
        x_label="Average BitOPS",
        y_label="Accuracy",
        plot_title="QuEE Accuracy vs. BitOPS",
        save_path=str(output_dir / "final_bitops_vs_accuracy.png"),
    )
    plot_curve(
        x_values=frame.average_bops,
        y_values=frame.accuracy,
        x_label="Average BOPs",
        y_label="Accuracy",
        plot_title="QuEE Accuracy vs. BOPs",
        save_path=str(output_dir / "final_bops_vs_accuracy.png"),
    )
    plot_curve(
        x_values=frame.average_exit_block,
        y_values=frame.accuracy,
        x_label="Average Exit Block",
        y_label="Accuracy",
        plot_title="QuEE Accuracy vs. Average Exit Block",
        save_path=str(output_dir / "final_exit_block_vs_accuracy.png"),
    )
    torch.save(
        {
            **router.state_dict(),
            "cluster_centers": clustered.centers,
            "cluster_error_rates": clustered.error_rates,
            "predictor_losses": predictor_losses,
            "predictor_test_rmses": predictor_test_rmses,
            "block_end_layers": block_ends,
            "block_flops": block_flops,
            "fixed_bitops": fixed_bitops,
            "maximum_path_bitops": maximum_path_bitops,
            "path_bops": bops,
            "maximum_path_bops": maximum_path_bops,
            "curve": rows,
            "static_path_metrics": static_rows,
        },
        output_dir / "quee.pt",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "paths": [list(path.bits) for path in paths],
                "predictor_final_losses": predictor_losses,
                "predictor_test_rmses": predictor_test_rmses,
                "best_accuracy": max(row["accuracy"] for row in rows),
                "minimum_normalized_bitops": min(row["normalized_bitops"] for row in rows),
                "minimum_normalized_bops": min(row["normalized_bops"] for row in rows),
            },
            indent=2,
        )
        + "\n"
    )
    logger.success("QuEE training and evaluation complete: {}", output_dir)


if __name__ == "__main__":
    main()
