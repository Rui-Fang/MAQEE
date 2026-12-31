from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from loguru import logger

from utils import get_nearest_value_index
from utils.metrics import plot_curve


class SimulateMixin:
    @torch.inference_mode()
    def simulate_exit(
        self,
        eval_dataset=None,
        thresholds: list[float] = None,
        thresholds_list: list[list[float]] | torch.Tensor | None = None,
    ) -> dict[str, list[Any]]:
        """Simulate first qualifying exits from one full-depth evaluation pass."""
        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        original_threshold = thresholds if thresholds is not None else self.model.exit_threshold

        self.model.eval()

        teacher_model = getattr(self.model, "teacher_model", None)
        teacher_pred_batches = []
        if teacher_model is not None:
            teacher_model.to(self.model.device).eval()
            logger.info("simulate_exit: teacher_model is set; using teacher-agreement for EDA/Oracle.")
        else:
            logger.warning("simulate_exit: teacher_model is NOT set; EDA/Oracle will use ground-truth labels.")

        highway_predictions_batches = []  # list of [H, B]
        highway_scores_batches = []  # list of [H, B]
        labels_batches = []
        final_pred_batches = []

        with self.model.early_exit_disabled():
            for inputs in eval_dataloader:
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                model_outputs = self.model(inputs["pixel_values"], return_exit_outputs=True)
                exit_outputs = model_outputs.exit_outputs
                exits_logits = torch.stack(exit_outputs.all_highway_logits, dim=0)
                exits_scores = torch.stack(exit_outputs.all_scores, dim=0)

                exits_preds = torch.argmax(exits_logits, dim=-1)
                highway_predictions_batches.append(exits_preds.detach().cpu())

                highway_scores_batches.append(exits_scores.detach().cpu())
                labels_batches.append(inputs["labels"].detach().cpu())
                final_pred_batches.append(torch.argmax(model_outputs.logits[0].detach().cpu(), dim=-1))

                if teacher_model is not None:
                    # Teacher agreement uses the final classifier prediction.
                    teacher_thr_backup = None
                    has_teacher_thr = hasattr(teacher_model, "exit_threshold")
                    try:
                        if has_teacher_thr:
                            teacher_thr_backup = teacher_model.exit_threshold
                            teacher_model.exit_threshold = 10.0
                        teacher_outputs = teacher_model(pixel_values=inputs["pixel_values"], return_dict=True)
                    finally:
                        if has_teacher_thr:
                            try:
                                teacher_model.exit_threshold = teacher_thr_backup
                            except Exception:
                                pass
                    if isinstance(teacher_outputs, dict):
                        teacher_logits = teacher_outputs.get("logits")
                    else:
                        teacher_logits = getattr(teacher_outputs, "logits", None)
                        if teacher_logits is None:
                            teacher_logits = teacher_outputs[0]
                    if teacher_logits is None:
                        raise RuntimeError(
                            "Teacher model outputs have no logits; cannot compute teacher-agreement metrics."
                        )
                    if not isinstance(teacher_logits, torch.Tensor):
                        teacher_logits = teacher_logits[0]
                    teacher_pred_batches.append(torch.argmax(teacher_logits.detach().cpu(), dim=-1))

        highway_predictions = torch.cat(highway_predictions_batches, dim=1).transpose(0, 1)  # [N, H]

        if len(highway_scores_batches[0].shape) == 2:
            highway_scores = torch.cat(highway_scores_batches, dim=1)  # [H, N]
            highway_scores = highway_scores.transpose(0, 1)  # [N, H]
        elif len(highway_scores_batches[0].shape) == 1:
            highway_scores = torch.stack(highway_scores_batches, dim=1).transpose(0, 1)  # [N, H]

        all_labels = torch.cat(labels_batches, dim=0).view(-1)  # [N]
        final_predictions = torch.cat(final_pred_batches, dim=0).view(-1)  # [N]
        if teacher_pred_batches:
            teacher_predictions = torch.cat(teacher_pred_batches, dim=0).view(-1)
        else:
            teacher_predictions = None
        device = highway_scores.device

        head_layer_list = sorted([int(k) for k in self.model.position_exits.keys()])
        total_layers = getattr(self.model, "total_layers", None)
        if total_layers is None:
            total_layers = getattr(getattr(self.model, "config", None), "num_hidden_layers", None)
        if total_layers is None:
            raise ValueError("Total layers not found (need model.total_layers or model.config.num_hidden_layers)")
        total_layers = int(total_layers)

        # Local import to avoid trainer<->bops import cycles during module initialization.
        from trainer.bops import compute_bops

        path_bops_costs = getattr(self, "bops_per_exit_path_override", None) or {}
        if not path_bops_costs and hasattr(self, "bops_config") and self.bops_config is not None:
            possible_exit_layers = head_layer_list + [total_layers]
            dummy_exit_counts = {layer: 1 for layer in possible_exit_layers}
            bops_results = compute_bops(self.model, self.bops_config, dummy_exit_counts, is_early_exit_model=True)
            if "bops_per_exit_path" in bops_results:
                path_bops_costs = bops_results["bops_per_exit_path"]
            else:
                logger.warning("bops_per_exit_path not found in compute_bops result. Using slow method.")

        head_idx_to_bops = []
        if path_bops_costs:
            for i in range(len(head_layer_list)):
                layer = head_layer_list[i]
                head_idx_to_bops.append(path_bops_costs.get(layer, 0))
            head_idx_to_bops.append(path_bops_costs.get(total_layers, 0))
            head_idx_to_bops_tensor = torch.tensor(head_idx_to_bops, device=device, dtype=torch.float32)
        else:
            head_idx_to_bops_tensor = None

        def calc_accuracy(input_thresholds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[int, int], float]:
            batch_size, num_heads = highway_predictions.shape


            exit_mask = highway_scores >= input_thresholds.unsqueeze(0)
            patience = int(getattr(self.model, "mcqueen_patience", 1))
            if patience > 1:
                agreement_streak = torch.ones_like(highway_predictions, dtype=torch.long)
                for head in range(1, num_heads):
                    agrees = highway_predictions[:, head] == highway_predictions[:, head - 1]
                    agreement_streak[:, head] = torch.where(
                        agrees,
                        agreement_streak[:, head - 1] + 1,
                        torch.ones_like(agreement_streak[:, head]),
                    )
                exit_mask &= agreement_streak >= patience
            final_exit_mask = torch.ones((batch_size, 1), device=device, dtype=torch.bool)
            full_mask = torch.cat([exit_mask, final_exit_mask], dim=1)  # [N, H+1]

            head_idx = full_mask.float().argmax(dim=1)  # [N]

            all_preds = torch.cat([highway_predictions, final_predictions.unsqueeze(1)], dim=1)
            prediction = all_preds.gather(1, head_idx.unsqueeze(1)).squeeze(1)

            exit_acc = (prediction == all_labels).float().mean()

            all_layers = torch.tensor(head_layer_list + [total_layers], device=device)
            exit_at = all_layers[head_idx]

            exit_at_dict = {i: int((exit_at == i).sum()) for i in range(1, total_layers + 1)}
            avg_exit_layer = exit_at.float().mean()

            if head_idx_to_bops_tensor is not None:
                avg_bops = head_idx_to_bops_tensor[head_idx].mean().item()
                return exit_acc, prediction, avg_exit_layer, exit_at_dict, avg_bops
            elif hasattr(self, "bops_config") and self.bops_config is not None:
                bops_results = compute_bops(self.model, self.bops_config, exit_at_dict, is_early_exit_model=True)
                return exit_acc, prediction, avg_exit_layer, exit_at_dict, bops_results["avg_bops_per_sample"]
            else:
                return exit_acc, prediction, avg_exit_layer, exit_at_dict, -1

        all_mean_thresholds, all_exit_accs, all_bops, all_exit_ats = [], [], [], []
        base_thresholds = torch.tensor(original_threshold, device=device, dtype=torch.float32)
        base_thresholds = torch.clamp(base_thresholds, 0.0, 1.0)

        _default_acc, _, _default_exit_at, _default_exit_at_dict, _default_avg_bops = calc_accuracy(base_thresholds)
        self.default_exit_at = _default_exit_at
        self.default_exit_acc = _default_acc
        self.default_avg_bops = _default_avg_bops
        self.default_exit_at_dict = _default_exit_at_dict

        if thresholds_list is None:
            for shift in torch.linspace(-1, 1, 501, device=device):
                th = torch.clamp(base_thresholds + shift, 0.0, 1.0)
                exit_acc, _, exit_at, exit_at_dict, avg_bops = calc_accuracy(th)
                all_mean_thresholds.append(th.mean().item())
                all_exit_accs.append(exit_acc.item())
                all_bops.append(avg_bops)
                all_exit_ats.append(exit_at.item())
        else:
            if isinstance(thresholds_list, torch.Tensor):
                cand = thresholds_list.detach().to(device=device, dtype=torch.float32)
            else:
                cand = torch.tensor(thresholds_list, device=device, dtype=torch.float32)

            if cand.ndim == 1:
                cand = cand.unsqueeze(0)

            if cand.shape[1] != base_thresholds.numel():
                raise ValueError(
                    f"thresholds_list second dim must be {base_thresholds.numel()} (num_heads), got {cand.shape[1]}"
                )

            for j in range(cand.shape[0]):
                th = torch.clamp(cand[j], 0.0, 1.0)
                exit_acc, _, exit_at, exit_at_dict, avg_bops = calc_accuracy(th)
                all_mean_thresholds.append(th.mean().item())
                all_exit_accs.append(exit_acc.item())
                all_bops.append(avg_bops)
                all_exit_ats.append(exit_at.item())

            if all_bops and all_bops[0] != -1:
                order = np.argsort(np.asarray(all_bops, dtype=np.float64)).tolist()
                all_mean_thresholds = [all_mean_thresholds[k] for k in order]
                all_exit_accs = [all_exit_accs[k] for k in order]
                all_bops = [all_bops[k] for k in order]
                all_exit_ats = [all_exit_ats[k] for k in order]

        per_exit_accuracies = []
        per_exit_confidences = []
        num_heads = highway_predictions.shape[1]
        for h in range(num_heads):
            head_preds = highway_predictions[:, h]
            head_acc = (head_preds == all_labels).float().mean().item()
            per_exit_accuracies.append(head_acc)
            head_scores = highway_scores[:, h]
            per_exit_confidences.append(head_scores.mean().item())

        final_acc = (final_predictions == all_labels).float().mean().item()
        per_exit_accuracies.append(final_acc)
        per_exit_confidences.append(1.0)

        self.per_exit_accuracies = per_exit_accuracies
        self.per_exit_confidences = per_exit_confidences
        self.exit_layer_positions = head_layer_list + [total_layers]

        try:
            if isinstance(original_threshold, torch.Tensor):
                th_list = original_threshold.detach().to(device=device, dtype=torch.float32).flatten()
            elif isinstance(original_threshold, (list, tuple)):
                th_list = torch.tensor(list(original_threshold), device=device, dtype=torch.float32)
            else:
                th_list = torch.tensor([float(original_threshold)] * num_heads, device=device, dtype=torch.float32)

            if th_list.numel() != num_heads:
                if th_list.numel() > num_heads:
                    th_list = th_list[:num_heads]
                else:
                    pad = torch.full((num_heads - th_list.numel(),), float(th_list[-1].item()), device=device)
                    th_list = torch.cat([th_list, pad], dim=0)

            def _compute_eda_oracle(_targets: torch.Tensor) -> dict[str, Any]:
                correct_mask = highway_predictions.eq(_targets.unsqueeze(1))
                exit_mask = highway_scores.ge(th_list.unsqueeze(0))
                decision_correct = (correct_mask & exit_mask) | (~correct_mask & ~exit_mask)

                any_correct = correct_mask.any(dim=1)
                first_correct_idx = correct_mask.float().argmax(dim=1)  # returns 0 when all False
                oracle_head_idx = torch.where(
                    any_correct, first_correct_idx, torch.full_like(first_correct_idx, num_heads)
                )
                oracle_layers = torch.tensor(head_layer_list + [total_layers], device=device, dtype=torch.long)[
                    oracle_head_idx
                ]

                final_correct = final_predictions.eq(_targets)
                oracle_correct = any_correct | final_correct

                if head_idx_to_bops_tensor is not None:
                    oracle_avg_bops = float(head_idx_to_bops_tensor[oracle_head_idx].mean().item())
                else:
                    oracle_avg_bops = 0.0

                return {
                    "exit_decision_accuracy": float(decision_correct.float().mean().item()),
                    "per_exit_decision_accuracy": decision_correct.float().mean(dim=0).detach().cpu().tolist(),
                    "oracle_accuracy": float(oracle_correct.float().mean().item()),
                    "oracle_avg_bops": float(oracle_avg_bops),
                    "oracle_exit_layer_mean": float(oracle_layers.float().mean().item()),
                    "oracle_exit_layer_median": float(oracle_layers.float().median().item()),
                    "oracle_layers_cpu": oracle_layers.detach().cpu(),
                }

            gt_targets = all_labels.to(device)
            gt_stats = _compute_eda_oracle(gt_targets)
            self.exit_decision_accuracy_gt = float(gt_stats["exit_decision_accuracy"])
            self.per_exit_decision_accuracy_gt = list(gt_stats["per_exit_decision_accuracy"])
            self.oracle_accuracy_gt = float(gt_stats["oracle_accuracy"])
            self.oracle_avg_bops_gt = float(gt_stats["oracle_avg_bops"])
            self.oracle_exit_layer_mean_gt = float(gt_stats["oracle_exit_layer_mean"])

            unique_layers_gt, counts_gt = torch.unique(gt_stats["oracle_layers_cpu"], return_counts=True)
            self.oracle_exit_layer_hist_gt = {int(k.item()): int(v.item()) for k, v in zip(unique_layers_gt, counts_gt)}

            if teacher_predictions is not None:
                teacher_targets = teacher_predictions.to(device)
                teacher_stats = _compute_eda_oracle(teacher_targets)
                self.exit_decision_accuracy_teacher = float(teacher_stats["exit_decision_accuracy"])
                self.per_exit_decision_accuracy_teacher = list(teacher_stats["per_exit_decision_accuracy"])
                self.oracle_accuracy_teacher = float(teacher_stats["oracle_accuracy"])
                self.oracle_avg_bops_teacher = float(teacher_stats["oracle_avg_bops"])
                self.oracle_exit_layer_mean_teacher = float(teacher_stats["oracle_exit_layer_mean"])

                unique_layers_t, counts_t = torch.unique(teacher_stats["oracle_layers_cpu"], return_counts=True)
                self.oracle_exit_layer_hist_teacher = {
                    int(k.item()): int(v.item()) for k, v in zip(unique_layers_t, counts_t)
                }

                self.eda_oracle_target_name = "teacher"
                self.exit_decision_accuracy = self.exit_decision_accuracy_teacher
                self.per_exit_decision_accuracy = self.per_exit_decision_accuracy_teacher
                self.oracle_accuracy = self.oracle_accuracy_teacher
                self.oracle_avg_bops = self.oracle_avg_bops_teacher
                self.oracle_exit_layer_mean = self.oracle_exit_layer_mean_teacher
                self.oracle_exit_layer_median = float(teacher_stats["oracle_exit_layer_median"])
                self.oracle_exit_layer_hist = dict(self.oracle_exit_layer_hist_teacher)
            else:
                logger.warning("Teacher model not found; using ground-truth labels for EDA/Oracle metrics.")
                self.eda_oracle_target_name = "ground_truth"
                self.exit_decision_accuracy = self.exit_decision_accuracy_gt
                self.per_exit_decision_accuracy = self.per_exit_decision_accuracy_gt
                self.oracle_accuracy = self.oracle_accuracy_gt
                self.oracle_avg_bops = self.oracle_avg_bops_gt
                self.oracle_exit_layer_mean = self.oracle_exit_layer_mean_gt
                self.oracle_exit_layer_median = float(gt_stats["oracle_exit_layer_median"])
                self.oracle_exit_layer_hist = dict(self.oracle_exit_layer_hist_gt)

            try:
                if teacher_predictions is not None:
                    teacher_gt_agree = float(teacher_predictions.eq(all_labels).float().mean().item())
                else:
                    teacher_gt_agree = -1.0
            except Exception:
                teacher_gt_agree = -1.0

            if teacher_predictions is not None and teacher_gt_agree >= 0.0:
                self.teacher_accuracy = float(teacher_gt_agree)
            else:
                self.teacher_accuracy = 0.0

            if teacher_predictions is not None:
                logger.info(
                    "EDA/Oracle computed: teacher(EDA={:.4f}, oracle_acc={:.4f}, oracle_layer_mean={:.3f}) "
                    "GT(EDA={:.4f}, oracle_acc={:.4f}, oracle_layer_mean={:.3f}) teacher_vs_gt={:.4f}",
                    float(self.exit_decision_accuracy_teacher),
                    float(self.oracle_accuracy_teacher),
                    float(self.oracle_exit_layer_mean_teacher),
                    float(self.exit_decision_accuracy_gt),
                    float(self.oracle_accuracy_gt),
                    float(self.oracle_exit_layer_mean_gt),
                    float(teacher_gt_agree),
                )
            else:
                logger.info(
                    "EDA/Oracle computed (GT): EDA={:.4f} oracle_acc={:.4f} oracle_layer_mean={:.3f}",
                    float(self.exit_decision_accuracy_gt),
                    float(self.oracle_accuracy_gt),
                    float(self.oracle_exit_layer_mean_gt),
                )
        except Exception:
            logger.exception("Failed to compute EDA/Oracle metrics; report will show zeros for these fields.")
            self.exit_decision_accuracy = 0.0
            self.per_exit_decision_accuracy = []
            self.oracle_accuracy = 0.0
            self.oracle_avg_bops = 0.0
            self.oracle_exit_layer_mean = 0.0
            self.oracle_exit_layer_median = 0.0
            self.oracle_exit_layer_hist = {}
            self.eda_oracle_target_name = "unknown"
            self.exit_decision_accuracy_gt = 0.0
            self.per_exit_decision_accuracy_gt = []
            self.oracle_accuracy_gt = 0.0
            self.oracle_avg_bops_gt = 0.0
            self.oracle_exit_layer_mean_gt = 0.0
            self.oracle_exit_layer_hist_gt = {}
            self.exit_decision_accuracy_teacher = 0.0
            self.per_exit_decision_accuracy_teacher = []
            self.oracle_accuracy_teacher = 0.0
            self.oracle_avg_bops_teacher = 0.0
            self.oracle_exit_layer_mean_teacher = 0.0
            self.oracle_exit_layer_hist_teacher = {}

        return {
            "thresholds": all_mean_thresholds,
            "accuracies": all_exit_accs,
            "average_bops": all_bops,
            "avg_exit_layers": all_exit_ats,
            "metric_name": "Accuracy",
        }

    def simulate_and_plot(
        self,
        target_acc,
        dataset=None,
    ) -> dict[str, Any]:
        output_dir = self.args.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        default_threshold = self.model.exit_threshold
        dataset = dataset if dataset is not None else self.eval_dataset

        simulation_results = self.simulate_exit(eval_dataset=dataset)
        metric_label = simulation_results.get("metric_name", "Accuracy")
        pth_save_path = f"{output_dir}/final_exit_layer_vs_accuracy.pth"

        df = pd.DataFrame(simulation_results)
        df = df.drop_duplicates(subset=["avg_exit_layers", "average_bops"])
        df.to_csv(f"{output_dir}/eval.csv", index=False)

        plot_curve(
            x_values=df.avg_exit_layers,
            y_values=df.accuracies,
            x_label="Average Exit Layer",
            plot_title=f"Average Exit Layer vs. {metric_label}",
            y_label=metric_label,
            save_path=f"{output_dir}/final_exit_layer_vs_accuracy.png",
        )
        plot_curve(
            x_values=df.average_bops,
            y_values=df.accuracies,
            x_label="Average BOPs",
            plot_title=f"Average BOPs vs. {metric_label}",
            y_label=metric_label,
            save_path=f"{output_dir}/final_bops_vs_accuracy.png",
        )

        torch.save(
            {
                "xint": df.avg_exit_layers,
                "yint": df.accuracies,
                "bops_x": df.average_bops,
                "bops_y": df.accuracies,
                "thresholds": simulation_results["thresholds"],
                "avg_exit_layers": simulation_results["avg_exit_layers"],
                "accuracies": simulation_results["accuracies"],
                "average_bops": simulation_results["average_bops"],
            },
            pth_save_path,
        )

        accuracies = torch.tensor(df.accuracies.to_list())
        avg_exit_layers = torch.tensor(df.avg_exit_layers.to_list())
        average_bops = torch.tensor(df.average_bops.to_list())

        def get_closest_value(x, y, target):
            index = get_nearest_value_index(x, target)
            if abs(x[index] - target) > 0.01 * target:
                return -1
            return y[index]

        layer_at_target_acc = get_closest_value(accuracies, avg_exit_layers, target_acc)

        threshold_str = (
            str(default_threshold.tolist()) if isinstance(default_threshold, torch.Tensor) else str(default_threshold)
        )
        eval_result = {
            f"avg_layer@{target_acc}": layer_at_target_acc,
            f"avg_bops@{target_acc}": get_closest_value(accuracies, average_bops, target_acc),
            "default_threshold": threshold_str,
            "avg_layer@default": self.default_exit_at.float().mean().item(),
            "avg_bops@default": self.default_avg_bops,
            "default_acc": self.default_exit_acc,
        }

        for key, value in eval_result.items():
            if isinstance(value, torch.Tensor):
                eval_result[key] = value.cpu().item()
            elif isinstance(value, np.float64):
                eval_result[key] = value.item()

        return eval_result
