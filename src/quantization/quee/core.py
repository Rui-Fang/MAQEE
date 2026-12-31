from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True, order=True)
class QuEEPath:
    """A quantization path ending at the classifier after its final block."""

    bits: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.bits:
            raise ValueError("A QuEE path must contain at least one block")
        if any(bit < 2 or bit > 8 for bit in self.bits):
            raise ValueError(f"Unsupported QuEE precision path: {self.bits}")
        if any(right > left for left, right in itertools.pairwise(self.bits)):
            raise ValueError(f"QuEE excludes low-to-high precision transitions: {self.bits}")

    @property
    def exit_block(self) -> int:
        return len(self.bits)

    def is_prefix_of(self, other: QuEEPath) -> bool:
        return len(self.bits) <= len(other.bits) and other.bits[: len(self.bits)] == self.bits

    def encode(self, num_blocks: int) -> torch.Tensor:
        if len(self.bits) > num_blocks:
            raise ValueError("Path is longer than the configured number of blocks")
        # Equation 14: [b1, ..., be, 0, ..., 0, e].
        return torch.tensor((*self.bits, *([0] * (num_blocks - len(self.bits))), len(self.bits)), dtype=torch.float32)


def enumerate_quee_paths(
    bit_levels: list[int] | tuple[int, ...],
    num_blocks: int,
    *,
    force_first_max: bool = True,
    max_paths: int = 50,
    seed: int = 777,
) -> list[QuEEPath]:
    """Enumerate paper-valid paths (precision may stay constant or decrease)."""
    levels = tuple(sorted({int(bit) for bit in bit_levels}, reverse=True))
    if not levels or num_blocks < 1:
        raise ValueError("QuEE requires at least one bit level and one block")
    if any(bit < 2 or bit > 8 for bit in levels):
        raise ValueError("QuEE bit levels must lie in [2, 8]")

    paths = []
    for length in range(1, int(num_blocks) + 1):
        for bits in itertools.product(levels, repeat=length):
            if force_first_max and bits[0] != levels[0]:
                continue
            if any(right > left for left, right in itertools.pairwise(bits)):
                continue
            paths.append(QuEEPath(bits))

    if len(paths) <= max_paths:
        return paths

    # The paper samples at most 50 paths. Preserve every prefix needed to make
    # the sampled paths executable, then fill the remaining slots randomly.
    generator = torch.Generator().manual_seed(seed)
    full_paths = [path for path in paths if len(path.bits) == num_blocks]
    order = torch.randperm(len(full_paths), generator=generator).tolist()
    selected: set[QuEEPath] = set()
    for index in order:
        candidate = full_paths[index]
        required = {QuEEPath(candidate.bits[:length]) for length in range(1, len(candidate.bits) + 1)}
        if len(selected | required) <= max_paths:
            selected |= required
    if not selected:
        selected.add(QuEEPath((levels[0],)))
    return sorted(selected, key=lambda path: (path.exit_block, path.bits), reverse=False)


def path_costs(
    paths: list[QuEEPath],
    block_flops: list[float] | torch.Tensor,
    *,
    maximum_bit: int | None = None,
    fixed_bitops: float = 0.0,
) -> torch.Tensor:
    """Equation 17 normalized BitOPS costs for each candidate path."""
    flops = torch.as_tensor(block_flops, dtype=torch.float64)
    if flops.ndim != 1 or len(flops) < max(path.exit_block for path in paths):
        raise ValueError("block_flops must provide one positive value per QuEE block")
    if (flops <= 0).any():
        raise ValueError("Every QuEE block must have positive FLOPs")
    if float(fixed_bitops) < 0:
        raise ValueError("Fixed QuEE BitOPS must be non-negative")
    max_bit = int(maximum_bit or max(max(path.bits) for path in paths))
    denominator = float(fixed_bitops) + float(flops.sum() * max_bit)
    costs = [
        (float(fixed_bitops) + float((flops[: path.exit_block] * torch.tensor(path.bits)).sum())) / denominator
        for path in paths
    ]
    return torch.tensor(costs, dtype=torch.float32)


def _squared_distances(samples: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    samples_norm = samples.square().sum(dim=1, keepdim=True)
    centers_norm = centers.square().sum(dim=1).unsqueeze(0)
    return (samples_norm + centers_norm - 2.0 * samples @ centers.T).clamp_min_(0.0)


def _kmeans(
    samples: torch.Tensor,
    clusters: int,
    *,
    n_init: int,
    max_iter: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    samples = samples.detach().float()
    clusters = min(int(clusters), len(samples))
    if clusters < 1:
        raise ValueError("K-means requires at least one cluster and one sample")
    best_centers = None
    best_assignments = None
    best_inertia = math.inf
    for initialization in range(int(n_init)):
        generator = torch.Generator(device=samples.device).manual_seed(seed + initialization)
        indices = torch.randperm(len(samples), generator=generator, device=samples.device)[:clusters]
        centers = samples[indices].clone()
        assignments = torch.full((len(samples),), -1, dtype=torch.long, device=samples.device)
        for _ in range(int(max_iter)):
            updated_assignments = _squared_distances(samples, centers).argmin(dim=1)
            if torch.equal(updated_assignments, assignments):
                break
            assignments = updated_assignments
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignments, samples)
            counts = torch.bincount(assignments, minlength=clusters).to(samples.dtype).unsqueeze(1)
            nonempty = counts.squeeze(1) > 0
            centers[nonempty] = sums[nonempty] / counts[nonempty]
            if (~nonempty).any():
                replacement = torch.randperm(len(samples), generator=generator, device=samples.device)[
                    : int((~nonempty).sum())
                ]
                centers[~nonempty] = samples[replacement]
        distances = _squared_distances(samples, centers)
        inertia = float(distances.gather(1, assignments.unsqueeze(1)).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers.clone()
            best_assignments = assignments.clone()
    if best_centers is None or best_assignments is None:
        raise RuntimeError("K-means did not produce a solution")
    return best_centers, best_assignments


@dataclass
class ClusteredErrorTargets:
    """Equation 11 empirical error rates for softmax-probability clusters."""

    centers: torch.Tensor  # [P, K, C]
    error_rates: torch.Tensor  # [P, K]

    @classmethod
    def fit(
        cls,
        probabilities: torch.Tensor,
        labels: torch.Tensor,
        *,
        num_clusters: int,
        n_init: int = 10,
        max_iter: int = 50,
        seed: int = 777,
    ) -> ClusteredErrorTargets:
        if probabilities.ndim != 3:
            raise ValueError("probabilities must have shape [samples, paths, classes]")
        labels = labels.view(-1).long()
        if len(labels) != probabilities.shape[0]:
            raise ValueError("labels and probabilities disagree on sample count")
        all_centers = []
        all_rates = []
        for path_index in range(probabilities.shape[1]):
            path_probabilities = probabilities[:, path_index].float()
            centers, assignments = _kmeans(
                path_probabilities,
                num_clusters,
                n_init=n_init,
                max_iter=max_iter,
                seed=seed + path_index * 1009,
            )
            errors = (path_probabilities.argmax(dim=1) != labels).float()
            sums = torch.zeros(len(centers), device=errors.device)
            sums.index_add_(0, assignments, errors)
            counts = torch.bincount(assignments, minlength=len(centers)).clamp_min(1).to(errors.dtype)
            all_centers.append(centers.cpu())
            all_rates.append((sums / counts).cpu())
        return cls(torch.stack(all_centers), torch.stack(all_rates))

    def targets(self, probabilities: torch.Tensor) -> torch.Tensor:
        """Map [N,P,C] probabilities to their cluster's empirical error."""
        if probabilities.shape[1:] != self.centers.shape[::2]:
            expected = (self.centers.shape[0], self.centers.shape[2])
            raise ValueError(f"Expected path/class dimensions {expected}, got {tuple(probabilities.shape[1:])}")
        result = []
        for path_index in range(probabilities.shape[1]):
            samples = probabilities[:, path_index].float()
            centers = self.centers[path_index].to(samples.device)
            cluster = _squared_distances(samples, centers).argmin(dim=1).cpu()
            result.append(self.error_rates[path_index][cluster])
        return torch.stack(result, dim=1)


def _entropy(probabilities: torch.Tensor) -> torch.Tensor:
    return -(probabilities.clamp_min(1.0e-8) * probabilities.clamp_min(1.0e-8).log()).sum(dim=-1)


def probability_features(current: torch.Tensor, previous: torch.Tensor | None) -> torch.Tensor:
    """Equation 13 features: two probability vectors, entropy, and maxima."""
    if previous is None:
        previous = torch.zeros_like(current)
    return torch.cat(
        (
            current,
            previous,
            _entropy(current).unsqueeze(1),
            _entropy(previous).unsqueeze(1),
            previous.max(dim=1).values.unsqueeze(1),
            current.max(dim=1).values.unsqueeze(1),
        ),
        dim=1,
    )


class _ErrorPredictor(nn.Module):
    def __init__(self, probability_feature_dim: int, path_dim: int, embedding_dim: int, hidden_dim: int):
        super().__init__()
        self.path_encoder = nn.Linear(path_dim, embedding_dim)
        self.network = nn.Sequential(
            nn.Linear(probability_feature_dim + embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, probability_feature: torch.Tensor, path_encoding: torch.Tensor) -> torch.Tensor:
        path_embedding = torch.relu(self.path_encoder(path_encoding))
        return self.network(torch.cat((probability_feature, path_embedding), dim=1)).squeeze(1)


class QuEEPredictorBank(nn.Module):
    """One lightweight future-error predictor for each decision gate."""

    def __init__(
        self,
        *,
        num_classes: int,
        num_blocks: int,
        embedding_dim: int = 8,
        hidden_dim: int = 32,
    ):
        super().__init__()
        self.num_blocks = int(num_blocks)
        feature_dim = 2 * int(num_classes) + 4
        path_dim = self.num_blocks + 1
        self.predictors = nn.ModuleList(
            [_ErrorPredictor(feature_dim, path_dim, embedding_dim, hidden_dim) for _ in range(self.num_blocks - 1)]
        )

    def predict(
        self,
        gate_index: int,
        current: torch.Tensor,
        previous: torch.Tensor | None,
        candidates: list[QuEEPath],
    ) -> torch.Tensor:
        """Predict errors for all sample/candidate pairs, returning [N,K]."""
        feature = probability_features(current, previous)
        path_encoding = torch.stack([path.encode(self.num_blocks) for path in candidates]).to(feature.device)
        sample_count, candidate_count = len(feature), len(candidates)
        expanded_feature = (
            feature[:, None, :].expand(sample_count, candidate_count, -1).reshape(sample_count * candidate_count, -1)
        )
        expanded_path = (
            path_encoding[None, :, :]
            .expand(sample_count, candidate_count, -1)
            .reshape(sample_count * candidate_count, -1)
        )
        return self.predictors[gate_index](expanded_feature, expanded_path).view(sample_count, candidate_count)

    def fit_predictors(
        self,
        probabilities: torch.Tensor,
        target_errors: torch.Tensor,
        paths: list[QuEEPath],
        *,
        epochs: int = 20,
        batch_size: int = 128,
        learning_rate: float = 1.0e-3,
        weight_decay: float = 1.0e-4,
        validation_fraction: float = 0.1,
        early_stopping_patience: int = 3,
        seed: int = 777,
        device: torch.device | str = "cpu",
    ) -> list[float]:
        if not 0.0 < validation_fraction < 1.0:
            raise ValueError("QuEE predictor validation_fraction must lie in (0, 1)")
        if len(probabilities) < 2:
            raise ValueError("QuEE predictor fitting requires at least two samples")
        path_to_index = {path: index for index, path in enumerate(paths)}
        self.to(device)
        final_losses = []
        for gate_index, predictor in enumerate(self.predictors):
            prefix_length = gate_index + 1
            prefixes = [path for path in paths if path.exit_block == prefix_length]
            rows: list[tuple[int, int]] = []
            for prefix in prefixes:
                for candidate_index, candidate in enumerate(paths):
                    if prefix.is_prefix_of(candidate):
                        rows.append((path_to_index[prefix], candidate_index))
            optimizer = torch.optim.Adam(
                predictor.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
            )
            generator = torch.Generator().manual_seed(seed + gate_index)
            sample_order = torch.randperm(len(probabilities), generator=generator)
            validation_sample_count = max(1, int(len(sample_order) * validation_fraction))
            validation_sample_count = min(validation_sample_count, len(sample_order) - 1)
            validation_samples = sample_order[:validation_sample_count]
            training_samples = sample_order[validation_sample_count:]

            def expand_samples(samples: torch.Tensor, row_count: int = len(rows)) -> torch.Tensor:
                row_offsets = torch.arange(row_count)
                return (samples[:, None] * row_count + row_offsets[None, :]).reshape(-1)

            validation_indices = expand_samples(validation_samples)
            training_indices = expand_samples(training_samples)
            best_loss = math.inf
            best_state = copy.deepcopy(predictor.state_dict())
            stale_epochs = 0

            def make_batch(flat: torch.Tensor, rows=rows, prefix_length=prefix_length):
                sample_indices = torch.div(flat, len(rows), rounding_mode="floor")
                row_indices = flat % len(rows)
                current_indices = torch.tensor([rows[index][0] for index in row_indices.tolist()])
                candidate_indices = torch.tensor([rows[index][1] for index in row_indices.tolist()])
                current = probabilities[sample_indices, current_indices].to(device)
                previous_indices = [
                    path_to_index[QuEEPath(paths[int(index)].bits[:-1])] if prefix_length > 1 else -1
                    for index in current_indices
                ]
                previous = (
                    probabilities[sample_indices, torch.tensor(previous_indices)].to(device)
                    if prefix_length > 1
                    else None
                )
                feature = probability_features(current, previous)
                encodings = torch.stack([paths[int(index)].encode(self.num_blocks) for index in candidate_indices]).to(
                    device
                )
                targets = target_errors[sample_indices, candidate_indices].to(device)
                return feature, encodings, targets

            for _ in range(int(epochs)):
                order = training_indices[torch.randperm(len(training_indices), generator=generator)]
                for start in range(0, len(order), int(batch_size)):
                    flat = order[start : start + int(batch_size)]
                    feature, encodings, targets = make_batch(flat)
                    prediction = predictor(feature, encodings)
                    loss = nn.functional.mse_loss(prediction, targets)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

                validation_sum = 0.0
                validation_items = 0
                predictor.eval()
                with torch.inference_mode():
                    for start in range(0, len(validation_indices), int(batch_size)):
                        flat = validation_indices[start : start + int(batch_size)]
                        feature, encodings, targets = make_batch(flat)
                        validation_loss = nn.functional.mse_loss(
                            predictor(feature, encodings),
                            targets,
                            reduction="sum",
                        )
                        validation_sum += float(validation_loss.cpu())
                        validation_items += len(flat)
                predictor.train()
                current_loss = validation_sum / max(validation_items, 1)
                if current_loss < best_loss:
                    best_loss = current_loss
                    best_state = copy.deepcopy(predictor.state_dict())
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= int(early_stopping_patience):
                        break
            predictor.load_state_dict(best_state)
            final_losses.append(best_loss)
        return final_losses

    @torch.inference_mode()
    def evaluate_predictors(
        self,
        probabilities: torch.Tensor,
        target_errors: torch.Tensor,
        paths: list[QuEEPath],
        *,
        batch_size: int = 128,
        device: torch.device | str = "cpu",
    ) -> list[float]:
        """Return test RMSE for each gate against the clustered error targets."""
        if probabilities.shape[:2] != target_errors.shape:
            raise ValueError("QuEE predictor probabilities and targets have incompatible shapes")
        path_to_index = {path: index for index, path in enumerate(paths)}
        self.to(device).eval()
        gate_rmses = []
        for gate_index, predictor in enumerate(self.predictors):
            prefix_length = gate_index + 1
            prefixes = [path for path in paths if path.exit_block == prefix_length]
            rows = [
                (path_to_index[prefix], candidate_index)
                for prefix in prefixes
                for candidate_index, candidate in enumerate(paths)
                if prefix.is_prefix_of(candidate)
            ]
            squared_error_sum = 0.0
            item_count = 0
            for start in range(0, len(probabilities) * len(rows), int(batch_size)):
                flat = torch.arange(start, min(start + int(batch_size), len(probabilities) * len(rows)))
                sample_indices = torch.div(flat, len(rows), rounding_mode="floor")
                row_indices = flat % len(rows)
                current_indices = torch.tensor([rows[index][0] for index in row_indices.tolist()])
                candidate_indices = torch.tensor([rows[index][1] for index in row_indices.tolist()])
                current = probabilities[sample_indices, current_indices].to(device)
                previous_indices = [
                    path_to_index[QuEEPath(paths[int(index)].bits[:-1])] if prefix_length > 1 else -1
                    for index in current_indices
                ]
                previous = (
                    probabilities[sample_indices, torch.tensor(previous_indices)].to(device)
                    if prefix_length > 1
                    else None
                )
                features = probability_features(current, previous)
                encodings = torch.stack([paths[int(index)].encode(self.num_blocks) for index in candidate_indices]).to(
                    device
                )
                targets = target_errors[sample_indices, candidate_indices].to(device)
                squared_error_sum += float(
                    nn.functional.mse_loss(
                        predictor(features, encodings),
                        targets,
                        reduction="sum",
                    ).cpu()
                )
                item_count += len(flat)
            gate_rmses.append(math.sqrt(squared_error_sum / max(item_count, 1)))
        return gate_rmses


class QuEERouter:
    def __init__(
        self,
        paths: list[QuEEPath],
        predictors: QuEEPredictorBank,
        costs: torch.Tensor,
    ):
        if len(paths) != len(costs):
            raise ValueError("QuEE path and cost counts differ")
        self.paths = paths
        self.predictors = predictors
        self.costs = costs.float()
        self.path_to_index = {path: index for index, path in enumerate(paths)}
        self.num_blocks = predictors.num_blocks

    @torch.inference_mode()
    def route(
        self,
        probabilities: torch.Tensor,
        *,
        cost_importance: float,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor | float]:
        if probabilities.shape[1] != len(self.paths):
            raise ValueError("Probability tensor does not match the configured QuEE paths")
        self.predictors.to(device).eval()
        sample_count = len(probabilities)
        selected_path = torch.full((sample_count,), -1, dtype=torch.long)
        active: dict[QuEEPath, torch.Tensor] = {
            QuEEPath((max(path.bits[0] for path in self.paths),)): torch.arange(sample_count)
        }
        for gate_index in range(self.num_blocks - 1):
            next_active: dict[QuEEPath, list[torch.Tensor]] = {}
            for prefix, sample_indices in active.items():
                if prefix.exit_block != gate_index + 1:
                    continue
                candidates = [path for path in self.paths if prefix.is_prefix_of(path)]
                current_index = self.path_to_index[prefix]
                current = probabilities[sample_indices, current_index].to(device)
                previous = None
                if prefix.exit_block > 1:
                    previous_index = self.path_to_index[QuEEPath(prefix.bits[:-1])]
                    previous = probabilities[sample_indices, previous_index].to(device)
                predicted_errors = self.predictors.predict(gate_index, current, previous, candidates)
                candidate_indices = torch.tensor([self.path_to_index[path] for path in candidates])
                objectives = predicted_errors.cpu() + float(cost_importance) * self.costs[candidate_indices]
                chosen = objectives.argmin(dim=1)
                for candidate_offset, candidate in enumerate(candidates):
                    mask = chosen == candidate_offset
                    if not mask.any():
                        continue
                    chosen_samples = sample_indices[mask]
                    if candidate.exit_block == prefix.exit_block:
                        selected_path[chosen_samples] = current_index
                    else:
                        next_prefix = QuEEPath((*prefix.bits, candidate.bits[prefix.exit_block]))
                        next_active.setdefault(next_prefix, []).append(chosen_samples)
            active = {prefix: torch.cat(groups) for prefix, groups in next_active.items()}

        for prefix, sample_indices in active.items():
            if prefix.exit_block != self.num_blocks:
                raise RuntimeError(f"Routing stopped at an incomplete path: {prefix.bits}")
            selected_path[sample_indices] = self.path_to_index[prefix]
        if (selected_path < 0).any():
            raise RuntimeError("QuEE failed to route every sample")

        sample_indices = torch.arange(sample_count)
        prediction = probabilities[sample_indices, selected_path].argmax(dim=1)
        return {
            "selected_path": selected_path,
            "prediction": prediction,
            "average_cost": float(self.costs[selected_path].mean()),
            "average_exit_block": float(
                torch.tensor([self.paths[index].exit_block for index in selected_path.tolist()]).float().mean()
            ),
        }

    def state_dict(self) -> dict:
        return {
            "paths": [list(path.bits) for path in self.paths],
            "costs": self.costs,
            "predictors": copy.deepcopy(self.predictors.state_dict()),
        }
