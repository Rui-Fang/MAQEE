import copy
import json
import os
import torch
import torch.nn.functional as F
from loguru import logger
from functools import partial
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from models.common.highway_outputs import ExitOutput
from utils import get_encoder_blocks, normalize_block_bitwidths


def _evaluate_threshold_grid(
    *,
    thresholds: torch.Tensor,
    highway_scores: torch.Tensor,
    correct_predictions: torch.Tensor,
    pgrs: torch.Tensor,
    head_bops: torch.Tensor,
    head_layers: torch.Tensor,
    risk_margin: float,
    chunk_size: int,
) -> dict[str, torch.Tensor]:
    """Evaluate a threshold grid in GPU chunks without scalar synchronization."""
    metric_chunks = {name: [] for name in ("acc", "bops", "loss", "bsr", "avg_exit_layer")}
    num_samples, num_heads = highway_scores.shape
    sample_index = torch.arange(num_samples, device=highway_scores.device)

    for start in range(0, thresholds.shape[0], chunk_size):
        threshold_chunk = thresholds[start : start + chunk_size]
        chunk_count = threshold_chunk.shape[0]
        exit_mask = highway_scores.unsqueeze(0) >= threshold_chunk.unsqueeze(1)
        final_mask = torch.ones(
            (chunk_count, num_samples, 1),
            device=highway_scores.device,
            dtype=torch.bool,
        )
        exit_index = torch.cat((exit_mask, final_mask), dim=2).to(torch.int8).argmax(dim=2)
        sample_indices = sample_index.unsqueeze(0).expand(chunk_count, -1)

        chosen_correct = correct_predictions[sample_indices, exit_index]
        chosen_loss = pgrs[sample_indices, exit_index]
        metric_chunks["acc"].append(chosen_correct.float().mean(dim=1))
        metric_chunks["loss"].append(chosen_loss.float().mean(dim=1))
        metric_chunks["bops"].append(head_bops[exit_index].float().mean(dim=1))
        metric_chunks["avg_exit_layer"].append(head_layers[exit_index].float().mean(dim=1))

        # A sample reaches head h iff none of heads < h accepted it.
        reached = torch.cat(
            (
                torch.ones((chunk_count, num_samples, 1), device=exit_mask.device, dtype=torch.bool),
                ~exit_mask[:, :, :-1].cummax(dim=2).values,
            ),
            dim=2,
        )
        near_boundary = (
            (highway_scores.unsqueeze(0) - threshold_chunk.unsqueeze(1)).abs() < risk_margin
        ) & reached
        metric_chunks["bsr"].append(near_boundary.float().mean(dim=(1, 2)))

    return {name: torch.cat(values, dim=0) for name, values in metric_chunks.items()}


def direct_pareto_threshold_search(
    *,
    highway_scores: torch.Tensor,
    correct_predictions: torch.Tensor,
    pgrs: torch.Tensor,
    head_bops: torch.Tensor,
    head_layers: torch.Tensor,
    target_acc: float,
    current_thresholds,
    risk_margin: float = 0.02,
    candidates_per_head: int = 17,
    chunk_size: int = 256,
    threshold_min: float = 0.0,
    threshold_max: float = 1.0,
) -> tuple[list[dict], dict, dict]:
    """Direct constrained threshold search over empirical score boundaries.

    A coarse Cartesian grid is formed from per-head empirical quantiles, then
    refined around the best constrained solution using neighboring observed
    scores.  Selection minimizes BOPs subject to the requested accuracy.
    """
    if highway_scores.ndim != 2:
        raise ValueError(f"Expected highway_scores [N, H], got {tuple(highway_scores.shape)}")
    if correct_predictions.shape != (highway_scores.shape[0], highway_scores.shape[1] + 1):
        raise ValueError("correct_predictions must have one column per exit plus the final head")
    if pgrs.shape != correct_predictions.shape:
        raise ValueError("pgrs and correct_predictions must have identical shapes")
    if candidates_per_head < 3:
        raise ValueError("candidates_per_head must be at least 3")
    threshold_min = float(threshold_min)
    threshold_max = float(threshold_max)
    if not 0.0 <= threshold_min <= threshold_max <= 1.0:
        raise ValueError(
            "Threshold bounds must satisfy 0 <= threshold_min <= threshold_max <= 1, "
            f"got [{threshold_min}, {threshold_max}]."
        )

    device = highway_scores.device
    num_heads = highway_scores.shape[1]
    current = torch.as_tensor(current_thresholds, device=device, dtype=torch.float32).flatten()
    if current.numel() == 1:
        current = current.expand(num_heads)
    if current.numel() != num_heads:
        current = torch.full((num_heads,), 0.8, device=device)
    current = current.clamp(threshold_min, threshold_max)

    quantile_points = torch.linspace(0.0, 1.0, candidates_per_head, device=device)
    coarse_axes = []
    for head in range(num_heads):
        observed = highway_scores[:, head].float()
        axis = torch.cat(
            (
                observed.new_tensor([0.0, 1.0]),
                torch.quantile(observed, quantile_points),
                current[head : head + 1],
            )
        ).clamp_(threshold_min, threshold_max)
        coarse_axes.append(torch.unique(axis, sorted=True))
    coarse_grid = torch.cartesian_prod(*coarse_axes).reshape(-1, num_heads)
    coarse_metrics = _evaluate_threshold_grid(
        thresholds=coarse_grid,
        highway_scores=highway_scores,
        correct_predictions=correct_predictions,
        pgrs=pgrs,
        head_bops=head_bops,
        head_layers=head_layers,
        risk_margin=risk_margin,
        chunk_size=chunk_size,
    )

    target = float(target_acc)

    def _select(metrics: dict[str, torch.Tensor]) -> int:
        values = {name: tensor.detach().cpu().numpy() for name, tensor in metrics.items()}
        feasible = values["acc"] >= target
        if bool(feasible.any()):
            indices = np.flatnonzero(feasible)
            order = sorted(
                indices.tolist(),
                key=lambda index: (
                    float(values["bops"][index]),
                    float(values["bsr"][index]),
                    float(values["loss"][index]),
                    float(values["acc"][index]) - target,
                ),
            )
            return int(order[0])
        best_acc = values["acc"].max()
        indices = np.flatnonzero(values["acc"] >= best_acc - 1e-12)
        return int(
            min(
                indices.tolist(),
                key=lambda index: (
                    float(values["bops"][index]),
                    float(values["bsr"][index]),
                    float(values["loss"][index]),
                ),
            )
        )

    coarse_selected = _select(coarse_metrics)
    coarse_center = coarse_grid[coarse_selected]

    # Refine with exact neighboring observed score boundaries.  Threshold
    # decisions only change when crossing an observed score.
    refine_axes = []
    radius = 4
    for head in range(num_heads):
        observed = torch.unique(highway_scores[:, head].float(), sorted=True)
        center_index = int(torch.searchsorted(observed, coarse_center[head]).item())
        low = max(0, center_index - radius)
        high = min(observed.numel(), center_index + radius + 1)
        refine_axes.append(
            torch.unique(
                torch.cat(
                    (
                        observed[low:high],
                        coarse_center[head : head + 1],
                        observed.new_tensor([threshold_min, threshold_max]),
                    )
                ).clamp_(threshold_min, threshold_max),
                sorted=True,
            )
        )
    refine_grid = torch.cartesian_prod(*refine_axes).reshape(-1, num_heads)
    refine_metrics = _evaluate_threshold_grid(
        thresholds=refine_grid,
        highway_scores=highway_scores,
        correct_predictions=correct_predictions,
        pgrs=pgrs,
        head_bops=head_bops,
        head_layers=head_layers,
        risk_margin=risk_margin,
        chunk_size=chunk_size,
    )

    all_thresholds = torch.cat((coarse_grid, refine_grid), dim=0)
    all_metrics = {
        name: torch.cat((coarse_metrics[name], refine_metrics[name]), dim=0)
        for name in coarse_metrics
    }
    selected_index = _select(all_metrics)

    acc_cpu = all_metrics["acc"].detach().cpu().numpy()
    bops_cpu = all_metrics["bops"].detach().cpu().numpy()
    order = np.lexsort((-acc_cpu, bops_cpu))
    frontier_indices = []
    best_accuracy = -float("inf")
    for index in order.tolist():
        accuracy = float(acc_cpu[index])
        if accuracy > best_accuracy + 1e-12:
            frontier_indices.append(index)
            best_accuracy = accuracy
    if selected_index not in frontier_indices:
        frontier_indices.append(selected_index)

    def _row(index: int) -> dict:
        return {
            "search_rank": int(index),
            "thresholds": all_thresholds[index].detach().cpu().numpy(),
            "acc": float(all_metrics["acc"][index]),
            "bops": float(all_metrics["bops"][index]),
            "loss": float(all_metrics["loss"][index]),
            "bsr": float(all_metrics["bsr"][index]),
            "avg_exit_layer": float(all_metrics["avg_exit_layer"][index]),
        }

    frontier = [_row(index) for index in frontier_indices]
    selected = _row(selected_index)
    oracle_acc = float(correct_predictions.any(dim=1).float().mean())
    metadata = {
        "evaluated_candidates": int(all_thresholds.shape[0]),
        "pareto_candidates": len(frontier),
        "oracle_accuracy": oracle_acc,
        "target_feasible_by_oracle": oracle_acc >= target,
        "target_met": selected["acc"] >= target,
        "threshold_min": threshold_min,
        "threshold_max": threshold_max,
    }
    return frontier, selected, metadata


def _find_batch_size(inputs):
    """Find batch size from inputs dict."""
    if isinstance(inputs, dict):
        for v in inputs.values():
            if hasattr(v, "size"):
                return v.size(0)
            if hasattr(v, "shape"):
                return v.shape[0]
    return None


def _robust_unit_scale(values):
    """Scale risk values without forcing the smallest observation to zero."""
    values = torch.as_tensor(values, dtype=torch.float32)
    if values.numel() == 0:
        return values
    finite = torch.isfinite(values)
    if not finite.any():
        return torch.full_like(values, 0.5)
    safe = values.clone()
    safe[~finite] = safe[finite].median()
    lo = torch.quantile(safe, 0.1)
    hi = torch.quantile(safe, 0.9)
    if float(hi - lo) < 1e-8:
        return torch.full_like(safe, 0.5)
    return ((safe - lo) / (hi - lo)).clamp(0.0, 1.0)


def _spread_head_metric_to_segments(values, exit_layers, num_layers):
    """Attribute each exit/final-head metric to blocks since the previous exit."""
    result = torch.zeros(int(num_layers), dtype=torch.float32)
    values = torch.as_tensor(values, dtype=torch.float32).flatten()
    endpoints = [int(layer) for layer in exit_layers] + [int(num_layers) - 1]
    start = 0
    for metric_idx, end in enumerate(endpoints):
        if metric_idx >= values.numel():
            break
        end = min(max(end, start), int(num_layers) - 1)
        result[start : end + 1] = values[metric_idx]
        start = end + 1
    return result


def _sequential_reach_mask(scores, thresholds, head_idx):
    """Samples reaching head_idx have failed every earlier exit condition."""
    if int(head_idx) == 0:
        return torch.ones(scores.shape[0], dtype=torch.bool, device=scores.device)
    return ~(scores[:, :head_idx] >= thresholds[:head_idx].unsqueeze(0)).any(dim=1)


def _solve_bops_constrained_allocation(costs, utilities, budget):
    """Exact Pareto dynamic program for one bit choice per transformer block."""
    if len(costs) != len(utilities):
        raise ValueError("costs and utilities must have one row per layer")
    states = [(0.0, 0.0, [])]
    for layer, (layer_costs, layer_utilities) in enumerate(zip(costs, utilities), start=1):
        if len(layer_costs) != len(layer_utilities):
            raise ValueError(f"Cost and utility counts differ at layer {layer}")
        candidates = []
        for cost, utility, choices in states:
            for option, (option_cost, option_utility) in enumerate(zip(layer_costs, layer_utilities)):
                new_cost = cost + float(option_cost)
                if new_cost <= float(budget) + 1e-6:
                    candidates.append(
                        (new_cost, utility + float(option_utility), choices + [option])
                    )
        candidates.sort(key=lambda state: (state[0], -state[1]))
        states = []
        best_utility = -float("inf")
        for candidate in candidates:
            if candidate[1] > best_utility + 1e-12:
                states.append(candidate)
                best_utility = candidate[1]
        if not states:
            raise ValueError(f"BOP budget {budget} is infeasible at layer {layer}")
    return max(states, key=lambda state: (state[1], -state[0]))


def _solve_bit_sum_constrained_allocation(
    costs,
    utilities,
    bit_options,
    target_total_bits,
):
    """Maximize utility with one choice per layer and an exact bit sum.

    Expected BOP cost is retained only as a deterministic tie-breaker. This
    makes the arithmetic-mean constraint independent of an early-exit policy:
    layers that are rarely reached can no longer receive free high precision.
    """
    if len(costs) != len(utilities):
        raise ValueError("costs and utilities must have one row per layer")
    options = [int(bit) for bit in bit_options]
    if not options:
        raise ValueError("bit_options must not be empty")
    if any(
        len(layer_costs) != len(options) or len(layer_utilities) != len(options)
        for layer_costs, layer_utilities in zip(costs, utilities)
    ):
        raise ValueError("each cost/utility row must have one entry per bit option")

    target = int(target_total_bits)
    min_total = len(costs) * min(options)
    max_total = len(costs) * max(options)
    if not min_total <= target <= max_total:
        raise ValueError(
            f"Target total bits {target} is infeasible for {len(costs)} layers "
            f"with options {options} (feasible range {min_total}..{max_total})."
        )

    # total_bits -> (cost, utility, option_indices)
    states = {0: (0.0, 0.0, [])}
    for layer, (layer_costs, layer_utilities) in enumerate(zip(costs, utilities), start=1):
        next_states = {}
        for total_bits, (cost, utility, choices) in states.items():
            for option, bit in enumerate(options):
                new_total = total_bits + bit
                if new_total > target:
                    continue
                candidate = (
                    cost + float(layer_costs[option]),
                    utility + float(layer_utilities[option]),
                    choices + [option],
                )
                incumbent = next_states.get(new_total)
                if incumbent is None or (
                    candidate[1] > incumbent[1] + 1e-12
                    or (
                        abs(candidate[1] - incumbent[1]) <= 1e-12
                        and candidate[0] < incumbent[0]
                    )
                ):
                    next_states[new_total] = candidate
        states = next_states
        if not states:
            raise ValueError(
                f"Target total bits {target} became infeasible at layer {layer}"
            )

    if target not in states:
        raise ValueError(
            f"Target total bits {target} is infeasible with options {options}."
        )
    return states[target]


class SearchStrategy:
    def __init__(self, trainer, *, quant_args=None):
        self.trainer = trainer
        self.quant_args = quant_args
        self.activation_ranges = {}
        self.teacher_activation_ranges = {}
        self.risk_ratios = torch.tensor([])
        self.default_exit_at_dict = {}

    @torch.no_grad()
    def capture_activation_ranges(self, eval_dataset=None):
        trainer = self.trainer
        model = trainer.model
        teacher_model = trainer.model.teacher_model
        self.activation_ranges = {}
        self.teacher_activation_ranges = {}

        def _local_update(inp, out):
            hidden_state = out[0] if isinstance(out, tuple) else out
            block_input = inp[0] if inp else None
            if isinstance(block_input, torch.Tensor) and block_input.shape == hidden_state.shape:
                return hidden_state - block_input
            return hidden_state

        def _update_stats(storage, name, hidden_state):
            current = storage.get(
                name,
                {"min": float("inf"), "max": float("-inf"), "rms_sum": 0.0, "batches": 0},
            )
            current["min"] = min(current["min"], hidden_state.min().item())
            current["max"] = max(current["max"], hidden_state.max().item())
            current["rms_sum"] += float(hidden_state.float().square().mean().sqrt().item())
            current["batches"] += 1
            storage[name] = current

        def get_activation_range(name, mod, inp, out):
            _update_stats(self.activation_ranges, name, _local_update(inp, out))

        def get_teacher_activation_range(name, mod, inp, out):
            _update_stats(self.teacher_activation_ranges, name, _local_update(inp, out))

        hooks = []
        for i, layer in enumerate(get_encoder_blocks(model)):
            hook = layer.register_forward_hook(partial(get_activation_range, f"encoder.layer.{i}"))
            hooks.append(hook)
        if teacher_model is not None:
            for i, layer in enumerate(get_encoder_blocks(teacher_model)):
                hook = layer.register_forward_hook(partial(get_teacher_activation_range, f"encoder.layer.{i}"))
                hooks.append(hook)
        return hooks

    @torch.no_grad()
    def evaluate_layerwise_sqnr(
        self,
        eval_dataset=None,
        metric_key_prefix="eval_sqnr_layerwise",
    ):
        trainer = self.trainer
        if not hasattr(trainer.model, "teacher_model") or trainer.model.teacher_model is None:
            logger.warning("Teacher model not found. Skipping layer-wise SQNR calculation.")
            return {f"{metric_key_prefix}_skipped_no_teacher": 1}

        quant_model = trainer.model
        teacher_model = trainer.model.teacher_model
        device = trainer.args.device

        quant_model.to(device).eval()
        teacher_model.to(device).eval()

        eval_dataloader = trainer.get_eval_dataloader(eval_dataset)

        quant_encoder_layers = get_encoder_blocks(quant_model)
        teacher_encoder_layers = get_encoder_blocks(teacher_model)

        if not quant_encoder_layers:
            raise ValueError(f"No encoder layers found for quant model {type(quant_model).__name__}.")
        if not teacher_encoder_layers:
            raise ValueError(f"No encoder layers found for teacher model {type(teacher_model).__name__}.")
        if len(quant_encoder_layers) != len(teacher_encoder_layers):
            raise ValueError(
                "Teacher/quant model must have the same number of encoder blocks for layer-wise SQNR. "
                f"Got quant={len(quant_encoder_layers)} teacher={len(teacher_encoder_layers)}. "
                f"Quant={type(quant_model).__name__} Teacher={type(teacher_model).__name__}."
            )

        num_layers = len(quant_encoder_layers)

        total_signal_power_per_layer = [0.0] * num_layers
        total_noise_power_per_layer = [0.0] * num_layers
        cumulative_signal_power_per_layer = [0.0] * num_layers
        cumulative_noise_power_per_layer = [0.0] * num_layers
        num_samples_processed = 0

        captured_quant_activations = {}
        captured_teacher_activations = {}

        def get_activation_hook(storage_dict, layer_identifier):
            def hook_fn(module, input_tensor, output_tensor):
                block_output = output_tensor[0] if isinstance(output_tensor, tuple) else output_tensor
                block_input = input_tensor[0] if input_tensor else None
                storage_dict[layer_identifier] = (
                    block_input.detach().float().cpu()
                    if isinstance(block_input, torch.Tensor)
                    else None,
                    block_output.detach().float().cpu(),
                )

            return hook_fn

        quant_hook_handles = []
        teacher_hook_handles = []
        thresholds = [(m, m.exit_threshold) for m in (quant_model, teacher_model) if hasattr(m, "exit_threshold")]

        try:
            for model, _ in thresholds:
                model.exit_threshold = 10.0
            for i in range(num_layers):
                layer_id = f"layer_{i}"
                q_hook = quant_encoder_layers[i].register_forward_hook(
                    get_activation_hook(captured_quant_activations, layer_id)
                )
                quant_hook_handles.append(q_hook)
                t_hook = teacher_encoder_layers[i].register_forward_hook(
                    get_activation_hook(captured_teacher_activations, layer_id)
                )
                teacher_hook_handles.append(t_hook)

            for inputs in eval_dataloader:
                inputs = trainer._prepare_inputs(inputs)
                current_batch_size = _find_batch_size(inputs)
                if current_batch_size is None:
                    continue

                if current_batch_size == 0:
                    continue

                captured_quant_activations.clear()
                captured_teacher_activations.clear()

                _ = quant_model(**inputs)
                _ = teacher_model(**{input_key: inputs[input_key] for input_key in inputs.keys() if input_key != "labels"})

                for i in range(num_layers):
                    layer_id = f"layer_{i}"
                    quant_capture = captured_quant_activations.get(layer_id)
                    teacher_capture = captured_teacher_activations.get(layer_id)

                    if quant_capture is None or teacher_capture is None:
                        continue
                    quant_input, quant_act = quant_capture
                    teacher_input, teacher_act = teacher_capture

                    if quant_act.shape != teacher_act.shape:
                        continue

                    # Use residual updates for allocation and cumulative error for diagnostics.
                    quant_local = (
                        quant_act - quant_input
                        if quant_input is not None and quant_input.shape == quant_act.shape
                        else quant_act
                    )
                    teacher_local = (
                        teacher_act - teacher_input
                        if teacher_input is not None and teacher_input.shape == teacher_act.shape
                        else teacher_act
                    )

                    teacher_act_flat = teacher_local.reshape(teacher_local.size(0), -1)
                    quant_act_flat = quant_local.reshape(quant_local.size(0), -1)
                    cumulative_teacher_flat = teacher_act.reshape(teacher_act.size(0), -1)
                    cumulative_quant_flat = quant_act.reshape(quant_act.size(0), -1)

                    signal_power_batch = torch.sum(teacher_act_flat**2, dim=1)
                    noise_batch = teacher_act_flat - quant_act_flat
                    noise_power_batch = torch.sum(noise_batch**2, dim=1)
                    cumulative_signal = torch.sum(cumulative_teacher_flat**2, dim=1)
                    cumulative_noise = torch.sum(
                        (cumulative_teacher_flat - cumulative_quant_flat) ** 2, dim=1
                    )

                    total_signal_power_per_layer[i] += torch.sum(signal_power_batch).item()
                    total_noise_power_per_layer[i] += torch.sum(noise_power_batch).item()
                    cumulative_signal_power_per_layer[i] += torch.sum(cumulative_signal).item()
                    cumulative_noise_power_per_layer[i] += torch.sum(cumulative_noise).item()

                num_samples_processed += current_batch_size
        finally:
            for model, threshold in thresholds:
                model.exit_threshold = threshold
            for handle in quant_hook_handles + teacher_hook_handles:
                handle.remove()

        metrics = {}
        if num_samples_processed == 0:
            logger.warning("No samples were processed successfully for layer-wise SQNR. Returning empty metrics.")
            return {f"{metric_key_prefix}_no_samples_processed": 1}

        def _sqnr_db(signal_p, noise_p):
            if noise_p == 0:
                return float("inf") if signal_p > 0 else 0.0
            sqnr_val = signal_p / noise_p
            if sqnr_val <= 0:
                return -float("inf") if signal_p > 0 else 0.0
            return 10 * torch.log10(torch.tensor(sqnr_val)).item()

        for i in range(num_layers):
            layer_id_str = f"encoder_layer_{i}"
            metrics[f"{metric_key_prefix}_{layer_id_str}_sqnr_db"] = _sqnr_db(
                total_signal_power_per_layer[i], total_noise_power_per_layer[i]
            )
            metrics[f"{metric_key_prefix}_{layer_id_str}_cumulative_sqnr_db"] = _sqnr_db(
                cumulative_signal_power_per_layer[i], cumulative_noise_power_per_layer[i]
            )

        return metrics

    def search_optimize_bits_dp(
        self,
        eval_dataset,
        sqnr,
        current_bitwidth,
        pgrs_norm=None,
        risk_ratios=None,
        qid_scores=None,
        min_bits=3,
        max_bits=6,
    ):
        """Allocate discrete weight bits by exact dynamic programming.

        Maximize sensitivity-weighted gains 4^-b_min - 4^-b at B = L * b_bar.
        Setting mpq_bits_target_average to None selects an expected-BOP budget
        instead.
        """
        trainer = self.trainer
        num_layers = int(getattr(trainer.bops_config, "num_hidden_layers"))

        sqnr_list = [0.0] * num_layers
        for key, val in sqnr.items():
            if (
                key.endswith("_sqnr_db")
                and "encoder_layer_" in key
                and "_cumulative_sqnr_db" not in key
            ):
                try:
                    parts = key.split("_")
                    if "layer" in parts:
                        idx = int(parts[parts.index("layer") + 1])
                        if 0 <= idx < num_layers:
                            sqnr_list[idx] = val
                except (ValueError, IndexError) as exc:
                    logger.debug("Failed to parse SQNR key '{}': {}", key, str(exc))

        # Higher noise corresponds to lower SQNR.
        sqnr_risk = [-x for x in sqnr_list]
        sqnr_risk_norm = _robust_unit_scale(sqnr_risk)

        exit_layers = (
            [cfg["transformer_layer_1_based"] - 1 for cfg in trainer.bops_config.exit_head_configs]
            if hasattr(trainer.bops_config, "exit_head_configs")
            else [3, 5, 7, 9]
        )

        pgr_risk = torch.zeros(num_layers, dtype=torch.float32)
        if pgrs_norm is not None:
            pgr_tensor = pgrs_norm if isinstance(pgrs_norm, torch.Tensor) else torch.tensor(pgrs_norm)
            if pgr_tensor.dim() > 1:
                pgr_tensor = pgr_tensor.mean(dim=0)
            pgr_risk = _spread_head_metric_to_segments(pgr_tensor.cpu(), exit_layers, num_layers)
        pgr_risk_norm = _robust_unit_scale(pgr_risk)

        bsr_risk = torch.zeros(num_layers, dtype=torch.float32)
        if risk_ratios is not None:
            rr_tensor = risk_ratios if isinstance(risk_ratios, torch.Tensor) else torch.tensor(risk_ratios)
            # BSR has no final-head boundary; leave the final segment at zero.
            bsr_risk = _spread_head_metric_to_segments(rr_tensor, exit_layers, num_layers)
        bsr_risk_norm = _robust_unit_scale(bsr_risk)

        qid_risk = torch.zeros(num_layers)
        if qid_scores is not None:
            for k, v in qid_scores.items():
                try:
                    idx = int(k.split("_")[1])
                    if 0 <= idx < num_layers:
                        qid_risk[idx] = v
                except (ValueError, IndexError) as exc:
                    logger.debug("Failed to parse QID key '{}': {}", k, str(exc))
        qid_risk_norm = _robust_unit_scale(qid_risk)

        qa = self.quant_args
        w_sqnr = float(getattr(qa, "mpq_bits_risk_w_sqnr", 1.0))
        w_pgr = float(getattr(qa, "mpq_bits_risk_w_pgr", 0.5))
        w_bsr = float(getattr(qa, "mpq_bits_risk_w_bsr", 0.5))
        w_qid = float(getattr(qa, "mpq_bits_risk_w_qid", 0.5))

        sensitivity = (
            w_sqnr * torch.as_tensor(sqnr_risk_norm)
            + w_pgr * pgr_risk_norm
            + w_bsr * bsr_risk_norm
            + w_qid * qid_risk_norm
        )

        sensitivity = _robust_unit_scale(sensitivity)
        sensitivity_floor = float(getattr(qa, "mpq_bits_sensitivity_floor", 0.05))
        sensitivity = sensitivity_floor + (1.0 - sensitivity_floor) * sensitivity

        if min_bits > max_bits:
            raise ValueError(f"min_bits ({min_bits}) must be <= max_bits ({max_bits})")

        def _set_bops_config(original_bops_config, bitwidths):
            default_bops_config = trainer.bops_config
            new_bops_config = copy.deepcopy(original_bops_config)

            bw = normalize_block_bitwidths(default_bops_config, bitwidths)
            default_a_bits = int(default_bops_config.transformer_layer_bits[0][1])
            new_bops_config.transformer_layer_bits = [(int(b), default_a_bits) for b in bw]
            return new_bops_config

        def _bops_cost_fn(new_bops_config, exit_dicts):
            from trainer.bops import compute_bops

            return compute_bops(trainer.model, new_bops_config, exit_dicts, is_early_exit_model=True)[
                "avg_bops_per_sample"
            ]

        current_bitwidth = normalize_block_bitwidths(trainer.bops_config, current_bitwidth)

        exit_at_dict = (
            self.default_exit_at_dict if self.default_exit_at_dict else {i: 1 for i in range(1, num_layers + 1)}
        )
        current_bops = _bops_cost_fn(
            _set_bops_config(trainer.bops_config, current_bitwidth), exit_at_dict
        )
        budget_ratio = float(getattr(qa, "mpq_bits_target_bops_ratio", 1.0))
        target_bops = current_bops * budget_ratio

        bit_options = list(range(int(min_bits), int(max_bits) + 1))
        base_bits = [int(min_bits)] * num_layers
        base_bops = _bops_cost_fn(_set_bops_config(trainer.bops_config, base_bits), exit_at_dict)
        target_average = getattr(qa, "mpq_bits_target_average", 4.0)
        if target_average is None and target_bops + 1e-6 < base_bops:
            raise ValueError(
                f"MPQ target BOPs {target_bops:.3f} is below the all-W{min_bits} minimum "
                f"{base_bops:.3f}."
            )

        layer_costs = []
        layer_utilities = []
        for layer_idx in range(num_layers):
            costs = []
            utilities = []
            for bit in bit_options:
                trial_bits = list(base_bits)
                trial_bits[layer_idx] = bit
                trial_bops = _bops_cost_fn(
                    _set_bops_config(trainer.bops_config, trial_bits), exit_at_dict
                )
                costs.append(max(0.0, float(trial_bops - base_bops)))
                utilities.append(
                    float(sensitivity[layer_idx])
                    * (4.0 ** (-int(min_bits)) - 4.0 ** (-int(bit)))
                )
            layer_costs.append(costs)
            layer_utilities.append(utilities)

        target_total_bits = None
        if target_average is None:
            incremental_budget = float(target_bops - base_bops)
            chosen_cost, chosen_utility, option_indices = _solve_bops_constrained_allocation(
                layer_costs, layer_utilities, incremental_budget
            )
            allocation_method = "exact_discrete_pareto_bops_constraint"
        else:
            requested_total = float(target_average) * num_layers
            target_total_bits = int(round(requested_total))
            if abs(requested_total - target_total_bits) > 1e-6:
                raise ValueError(
                    "quant.mpq_bits_target_average must produce an integer total bit count: "
                    f"average={target_average}, layers={num_layers}, total={requested_total}."
                )
            chosen_cost, chosen_utility, option_indices = (
                _solve_bit_sum_constrained_allocation(
                    layer_costs,
                    layer_utilities,
                    bit_options,
                    target_total_bits,
                )
            )
            allocation_method = "exact_discrete_utility_fixed_arithmetic_mean"
        candidate_bits = [bit_options[option] for option in option_indices]

        logger.info(f"Final Bitwidth Allocation: {candidate_bits}")
        final_cfg = _set_bops_config(trainer.bops_config, candidate_bits)
        final_bops = _bops_cost_fn(final_cfg, exit_at_dict)
        if target_total_bits is None:
            logger.info(
                "Final BOPs: {:.2f} (budget {:.2f}, utility {:.6f})",
                final_bops,
                target_bops,
                chosen_utility,
            )
        else:
            logger.info(
                "Final arithmetic mean: {:.6f} (sum {}, target {:.6f}); "
                "expected BOPs: {:.2f}; utility {:.6f}",
                sum(candidate_bits) / num_layers,
                sum(candidate_bits),
                float(target_average),
                final_bops,
                chosen_utility,
            )

        audit = {
            "method": allocation_method,
            "current_bits": list(current_bitwidth),
            "chosen_bits": candidate_bits,
            "target_average_bits": (
                None if target_average is None else float(target_average)
            ),
            "target_total_bits": target_total_bits,
            "actual_average_bits": sum(candidate_bits) / num_layers,
            "actual_total_bits": sum(candidate_bits),
            "current_bops": float(current_bops),
            "target_bops": float(target_bops),
            "final_bops": float(final_bops),
            "base_bops": float(base_bops),
            "chosen_incremental_bops": float(chosen_cost),
            "sensitivity": sensitivity.tolist(),
            "components": {
                "sqnr_risk": torch.as_tensor(sqnr_risk_norm).tolist(),
                "pgr_risk": torch.as_tensor(pgr_risk_norm).tolist(),
                "bsr_risk": torch.as_tensor(bsr_risk_norm).tolist(),
                "qid_risk": torch.as_tensor(qid_risk_norm).tolist(),
            },
            "bit_options": bit_options,
            "layer_incremental_bops": layer_costs,
            "layer_utilities": layer_utilities,
            "exit_distribution": {str(k): int(v) for k, v in exit_at_dict.items()},
        }
        audit_path = os.path.join(trainer.args.output_dir, "layer_allocation_audit.json")
        os.makedirs(trainer.args.output_dir, exist_ok=True)
        with open(audit_path, "w", encoding="utf-8") as handle:
            json.dump(audit, handle, indent=2)
        logger.info("Layer allocation audit: {}", audit_path)

        return candidate_bits

    @torch.no_grad()
    def search_optimize_thresholds(
        self,
        eval_dataset,
        sqnr=None,
        target_acc=0.87,
        lambda_values=None,
    ):
        """Return thresholds, per-sample exit losses, BSR by head, and QID by block."""
        trainer = self.trainer
        qa = self.quant_args
        risk_margin = float(getattr(qa, "mpq_threshold_risk_margin", 0.02))

        if hasattr(trainer.bops_config, "exit_head_configs"):
            exit_layers = [cfg["transformer_layer_1_based"] for cfg in trainer.bops_config.exit_head_configs]
        else:
            logger.warning("bops_config does not have exit_head_configs. Using default [4, 6, 8, 10].")
            exit_layers = [4, 6, 8, 10]

        final_layer = int(getattr(trainer.bops_config, "num_hidden_layers"))
        if not hasattr(trainer.model, "teacher_model") or trainer.model.teacher_model is None:
            raise ValueError("Teacher model not set. Please set the teacher model before calling this method.")

        student_model = trainer.model
        teacher_model = trainer.model.teacher_model
        device = trainer.args.device

        eval_dataloader = trainer.get_eval_dataloader(eval_dataset)

        student_model.to(device).eval()
        teacher_model.to(device).eval()

        all_highway_scores = []
        all_pgrs = []
        all_correct_predictions = []

        current_thr = student_model.exit_threshold
        has_teacher_threshold = hasattr(teacher_model, "exit_threshold")
        if has_teacher_threshold:
            teacher_thr = teacher_model.exit_threshold
        hooks = self.capture_activation_ranges()
        try:
            student_model.exit_threshold = 10.0
            if has_teacher_threshold:
                teacher_model.exit_threshold = 10.0
            for inputs in eval_dataloader:
                inputs = {k: v.to(student_model.device) for k, v in inputs.items()}
                labels = inputs["labels"].to(device)
                outputs = trainer.model(inputs["pixel_values"], return_exit_outputs=True)
                _ = teacher_model(inputs["pixel_values"])

                exit_output: ExitOutput = outputs.exit_outputs

                current_scores = torch.stack(exit_output.all_scores, dim=1)
                all_highway_scores.append(current_scores)

                final_logits = outputs.logits[0] if isinstance(outputs.logits, tuple) else outputs.logits
                highway_logit = torch.stack(exit_output.all_highway_logits + (final_logits,), dim=1)

                preds = highway_logit.argmax(dim=-1)
                correct = preds == labels.unsqueeze(1)
                all_correct_predictions.append(correct)

                b_size, h_plus_1, n_classes = highway_logit.shape
                flat_logits = highway_logit.reshape(b_size * h_plus_1, n_classes)
                flat_labels = labels.repeat_interleave(h_plus_1)

                loss = F.cross_entropy(flat_logits, flat_labels, reduction="none")
                loss = loss.view(b_size, h_plus_1)
                all_pgrs.append(loss)
        finally:
            student_model.exit_threshold = current_thr
            if has_teacher_threshold:
                teacher_model.exit_threshold = teacher_thr
            for hook in hooks:
                hook.remove()

        highway_scores = torch.cat(all_highway_scores, dim=0)  # [TotalSamples, H]
        pgrs = torch.cat(all_pgrs, dim=0)  # [TotalSamples, H+1]
        correct_predictions = torch.cat(all_correct_predictions, dim=0)  # [TotalSamples, H+1]

        from trainer.bops import compute_bops

        # One sample per path gives costs in the same order as the logits.
        paths = exit_layers + [final_layer]
        bops_results = compute_bops(
            student_model, trainer.bops_config, dict.fromkeys(paths, 1), is_early_exit_model=True
        )
        path_costs = bops_results["bops_per_exit_path"]
        head_idx_to_bops_tensor = torch.tensor(
            [path_costs[layer] for layer in paths], device=highway_scores.device, dtype=torch.float32
        )

        plt.figure(figsize=(10, 6))
        for i in range(pgrs.shape[1]):
            sns.histplot(
                x=pgrs[:, i].reshape(-1).cpu(),
                bins=50,
                kde=True,
                stat="density",
                label=f"Head {i}",
                alpha=0.5,
            )
        plt.legend()
        hist_path = os.path.join(trainer.args.output_dir, "pgrs_hist.png")
        plt.savefig(hist_path)
        plt.close()

        if lambda_values is not None:
            logger.warning("lambda_values is ignored by direct Pareto threshold search.")

        candidates_per_head = int(getattr(qa, "mpq_threshold_candidates_per_head", 17))
        search_chunk_size = int(getattr(qa, "mpq_threshold_search_chunk_size", 256))
        threshold_min = float(getattr(qa, "mpq_threshold_min", 0.0))
        threshold_max = float(getattr(qa, "mpq_threshold_max", 1.0))
        head_position_tensor = torch.tensor(
            exit_layers + [final_layer],
            device=highway_scores.device,
            dtype=torch.float32,
        )
        scan_results, selected, search_metadata = direct_pareto_threshold_search(
            highway_scores=highway_scores,
            correct_predictions=correct_predictions,
            pgrs=pgrs,
            head_bops=head_idx_to_bops_tensor,
            head_layers=head_position_tensor,
            target_acc=float(target_acc),
            current_thresholds=current_thr,
            risk_margin=risk_margin,
            candidates_per_head=candidates_per_head,
            chunk_size=search_chunk_size,
            threshold_min=threshold_min,
            threshold_max=threshold_max,
        )
        logger.info(
            "Direct Pareto threshold search evaluated {} candidates; frontier={} oracle_acc={:.4f} "
            "target_feasible_by_oracle={} target_met={}.",
            search_metadata["evaluated_candidates"],
            search_metadata["pareto_candidates"],
            search_metadata["oracle_accuracy"],
            search_metadata["target_feasible_by_oracle"],
            search_metadata["target_met"],
        )
        if not search_metadata["target_feasible_by_oracle"]:
            logger.warning(
                "target_acc={:.4f} exceeds oracle exit accuracy={:.4f}; no threshold policy can satisfy it.",
                float(target_acc),
                search_metadata["oracle_accuracy"],
            )
        elif not search_metadata["target_met"]:
            logger.warning(
                "Discrete threshold candidates did not meet target_acc={:.4f}; selected maximum-accuracy policy.",
                float(target_acc),
            )

        self.threshold_scan_results = scan_results
        self.threshold_scan_candidates = [
            [float(x) for x in np.asarray(r["thresholds"], dtype=np.float64).tolist()] for r in scan_results
        ]
        self.selected_threshold_metrics = {
            "acc": float(selected["acc"]),
            "bops": float(selected["bops"]),
            "loss": float(selected["loss"]),
            "bsr": float(selected["bsr"]),
            "avg_exit_layer": float(selected.get("avg_exit_layer", 0.0)),
        }

        threshold_values = torch.tensor(selected["thresholds"], device=highway_scores.device, dtype=torch.float32)

        try:
            import csv
            from pathlib import Path

            out_dir = str(getattr(trainer.args, "output_dir", "") or "")
            if out_dir:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                csv_path = os.path.join(out_dir, "eval.csv")

                selected_rank = int(selected["search_rank"])
                rows = []
                for r in sorted(scan_results, key=lambda x: (float(x["bops"]), -float(x["acc"]))):
                    thr = [float(x) for x in np.asarray(r["thresholds"], dtype=np.float64).tolist()]
                    rows.append(
                        {
                            "search_rank": int(r["search_rank"]),
                            "acc": float(r["acc"]),
                            "bops": float(r["bops"]),
                            "loss": float(r["loss"]),
                            "bsr": float(r["bsr"]),
                            "avg_exit_layer": float(r.get("avg_exit_layer", 0.0)),
                            "thresholds": json.dumps(thr),
                            "selected": int(int(r["search_rank"]) == selected_rank),
                        }
                    )

                fieldnames = [
                    "search_rank",
                    "acc",
                    "bops",
                    "loss",
                    "bsr",
                    "avg_exit_layer",
                    "thresholds",
                    "selected",
                ]
                with open(csv_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(rows)
                logger.info(
                    "Saved direct-search Pareto frontier to {} (rows={}).",
                    csv_path,
                    len(rows),
                )
        except Exception:
            logger.exception("Failed to save direct threshold-search results to eval.csv")
        logger.info(
            "Direct threshold search selected: acc={:.4f}, bops={:.3e}, loss={:.4f}, bsr={:.4f}",
            selected["acc"],
            selected["bops"],
            selected["loss"],
            selected["bsr"],
        )
        risk_layers = []
        for i, threshold in enumerate(threshold_values):
            reached_layer = _sequential_reach_mask(highway_scores, threshold_values, i)
            near_threshold = (
                (highway_scores[:, i] - threshold).abs() < risk_margin
            ) & reached_layer
            risk_layers.append(near_threshold.sum().item())

        self.risk_ratios = torch.tensor(risk_layers) / int(highway_scores.shape[0])

        self.qid_scores = {}
        for i, _ in enumerate(get_encoder_blocks(trainer.model)):
            act_range = self.activation_ranges.get(f"encoder.layer.{i}", {"min": 0, "max": 0})
            teacher_act_range = self.teacher_activation_ranges.get(f"encoder.layer.{i}", {"min": 0, "max": 0})
            act_rms = float(act_range.get("rms_sum", 0.0)) / max(
                1, int(act_range.get("batches", 0))
            )
            teacher_rms = float(teacher_act_range.get("rms_sum", 0.0)) / max(
                1, int(teacher_act_range.get("batches", 0))
            )
            ratio = (act_rms + 1e-8) / (teacher_rms + 1e-8)
            qid = float(np.log(ratio) ** 2)
            self.qid_scores[f"layer_{i}"] = qid

        head_position = torch.tensor(exit_layers + [final_layer], device=highway_scores.device)
        exit_mask = highway_scores >= threshold_values.unsqueeze(0)
        final_exit_mask = torch.ones((highway_scores.shape[0], 1), device=highway_scores.device, dtype=torch.bool)
        full_mask = torch.cat([exit_mask, final_exit_mask], dim=1)
        exit_index = full_mask.float().argmax(dim=1)
        exit_at = head_position[exit_index]
        self.default_exit_at_dict = {
            i: int((exit_at == i).sum()) for i in range(1, final_layer + 1) if int((exit_at == i).sum()) > 0
        }

        return threshold_values, pgrs, self.risk_ratios, self.qid_scores
