import numpy as np
import torch
from transformers.trainer_utils import EvalPrediction


def preprocess_logits_for_metrics(logits, labels):
    if not isinstance(logits, tuple):
        return logits

    if len(logits) == 2:
        return logits

    if len(logits) == 1:
        return logits[0]

    return logits


def select_posthoc_early_stop_metric(
    *,
    thresholds: torch.Tensor,
    accuracies: torch.Tensor,
    average_exit_layers: torch.Tensor,
    target_acc: float,
):
    """Select the cheapest feasible policy, or mean sweep accuracy."""
    feasible = accuracies >= float(target_acc)
    mean_accuracy = float(accuracies.mean().item())
    best_accuracy = float(accuracies.max().item())
    if bool(feasible.any()):
        feasible_indices = torch.where(feasible)[0]
        feasible_exits = average_exit_layers[feasible_indices]
        best_local = int(torch.argmin(feasible_exits).item())
        selected_index = int(feasible_indices[best_local].item())
        return {
            "mode": "target_exit_layer",
            "value": float(average_exit_layers[selected_index].item()),
            "threshold": float(thresholds[selected_index].item()),
            "accuracy": float(accuracies[selected_index].item()),
            "mean_accuracy": mean_accuracy,
            "best_accuracy": best_accuracy,
        }
    return {
        "mode": "mean_accuracy",
        "value": mean_accuracy,
        "threshold": float(thresholds[int(torch.argmax(accuracies).item())].item()),
        "accuracy": best_accuracy,
        "mean_accuracy": mean_accuracy,
        "best_accuracy": best_accuracy,
    }


def _compute_posthoc_sweep_metrics(
    *,
    highway_predictions,
    highway_scores,
    final_predictions,
    labels,
    exit_layers,
    total_layers,
    target_acc,
    threshold_min,
    threshold_max,
    threshold_steps,
    patience=1,
):
    """Compute a uniform-threshold curve from compact prediction payloads."""
    predictions = torch.as_tensor(highway_predictions, dtype=torch.long)
    scores = torch.as_tensor(highway_scores, dtype=torch.float32)
    final = torch.as_tensor(final_predictions, dtype=torch.long).reshape(-1)
    labels_tensor = torch.as_tensor(labels, dtype=torch.long).reshape(-1)
    if predictions.ndim != 2 or scores.shape != predictions.shape:
        raise ValueError(
            "Expected highway predictions/scores shaped [samples, heads], got "
            f"{tuple(predictions.shape)} and {tuple(scores.shape)}"
        )
    if predictions.shape[0] != labels_tensor.numel() or final.numel() != labels_tensor.numel():
        raise ValueError("Post-hoc payload sample count does not match labels")

    thresholds = torch.linspace(
        float(threshold_min),
        float(threshold_max),
        int(threshold_steps),
        dtype=torch.float32,
    )
    num_samples = predictions.shape[0]
    eligible = torch.ones_like(predictions, dtype=torch.bool)
    if int(patience) > 1:
        streak = torch.ones_like(predictions, dtype=torch.long)
        for index in range(1, predictions.shape[1]):
            agrees = predictions[:, index].eq(predictions[:, index - 1])
            streak[:, index] = torch.where(agrees, streak[:, index - 1] + 1, 1)
        eligible = streak.ge(int(patience))
    exit_mask = (scores.unsqueeze(0) >= thresholds[:, None, None]) & eligible.unsqueeze(0)
    final_mask = torch.ones((thresholds.numel(), num_samples, 1), dtype=torch.bool)
    head_indices = torch.cat([exit_mask, final_mask], dim=2).to(torch.int64).argmax(dim=2)
    all_predictions = torch.cat([predictions, final.unsqueeze(1)], dim=1)
    selected_predictions = all_predictions.unsqueeze(0).expand(thresholds.numel(), -1, -1).gather(
        2, head_indices.unsqueeze(-1)
    ).squeeze(-1)
    accuracies = selected_predictions.eq(labels_tensor.unsqueeze(0)).to(torch.float64).mean(dim=1)

    layer_lookup = torch.tensor([int(x) for x in exit_layers] + [int(total_layers)], dtype=torch.float64)
    average_exit_layers = layer_lookup[head_indices].mean(dim=1)
    selected = select_posthoc_early_stop_metric(
        thresholds=thresholds,
        accuracies=accuracies,
        average_exit_layers=average_exit_layers,
        target_acc=float(target_acc),
    )
    metrics = {
        "early_stop_feasible": float(selected["mode"] == "target_exit_layer"),
        "early_stop_sweep_mean_accuracy": float(selected["mean_accuracy"]),
        "early_stop_sweep_best_accuracy": float(selected["best_accuracy"]),
        "early_stop_selected_accuracy": float(selected["accuracy"]),
        "early_stop_selected_threshold": float(selected["threshold"]),
    }
    if selected["mode"] == "target_exit_layer":
        metrics["early_stop_target_exit_layer"] = float(selected["value"])
    return metrics


def compute_metrics_with_exit(
    eval_pred: EvalPrediction,
    total_layers=None,
    exit_layers=None,
    target_acc=None,
    threshold_min=0.6,
    threshold_max=1.0,
    threshold_steps=21,
    patience=1,
    bops_config=None,
    compute_bops_fn=None,
    base_metrics_fn=None,
):
    metrics = {}
    compact_sweep_payload = None
    if isinstance(eval_pred.predictions, tuple) and len(eval_pred.predictions) == 5:
        main_logits, exit_layer, highway_predictions, highway_scores, final_predictions = eval_pred.predictions
        compact_sweep_payload = (highway_predictions, highway_scores, final_predictions)
    elif isinstance(eval_pred.predictions, tuple) and len(eval_pred.predictions) == 2:
        main_logits, exit_layer = eval_pred.predictions
    else:
        main_logits, exit_layer = eval_pred.predictions, None

    if base_metrics_fn is not None:
        metrics.update(base_metrics_fn(EvalPrediction(predictions=main_logits, label_ids=eval_pred.label_ids)))

    if exit_layer is not None:
        exit_layer = np.array(exit_layer).flatten()
        for i in range(total_layers):
            metrics[f"exit_at/layer_{i + 1}"] = 0
        unique, counts = np.unique(exit_layer, return_counts=True)
        for i, u in enumerate(unique):
            metrics[f"exit_at/layer_{u}"] = int(counts[i])
        metrics["average_exit_at"] = float(exit_layer.mean())
        metrics["speed-up"] = float(total_layers) / float(exit_layer.mean())
        if bops_config is not None and compute_bops_fn is not None:
            exit_layer_dict = {int(u): int(c) for u, c in zip(unique, counts)}
            metrics.update(compute_bops_fn(bops_config, exit_layer_dict))

    if compact_sweep_payload is not None and target_acc is not None:
        highway_predictions, highway_scores, final_predictions = compact_sweep_payload
        metrics.update(
            _compute_posthoc_sweep_metrics(
                highway_predictions=highway_predictions,
                highway_scores=highway_scores,
                final_predictions=final_predictions,
                labels=eval_pred.label_ids,
                exit_layers=exit_layers,
                total_layers=total_layers,
                target_acc=target_acc,
                threshold_min=threshold_min,
                threshold_max=threshold_max,
                threshold_steps=threshold_steps,
                patience=patience,
            )
        )
    return metrics
