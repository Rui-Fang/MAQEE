import math
from types import SimpleNamespace

import torch

from trainer.search_strategy import (
    SearchStrategy,
    _robust_unit_scale,
    _sequential_reach_mask,
    _solve_bit_sum_constrained_allocation,
    _solve_bops_constrained_allocation,
    _spread_head_metric_to_segments,
    direct_pareto_threshold_search,
)


def test_threshold_search_qid_uses_batch_mean_residual_rms(monkeypatch, tmp_path):
    class Block(torch.nn.Module):
        def __init__(self, offset):
            super().__init__()
            self.offset = offset

        def forward(self, x):
            return x + (x + self.offset)

    class Encoder(torch.nn.Module):
        device = torch.device("cpu")

        def __init__(self, offset, threshold):
            super().__init__()
            self.main_model = torch.nn.Module()
            self.main_model.layers = torch.nn.ModuleList([Block(0), Block(offset)])
            self.exit_threshold = threshold
            self.calls = 0

        def forward(self, pixel_values, return_exit_outputs=False):
            assert self.exit_threshold == 10.0
            self.calls += 1
            x = pixel_values
            for block in self.main_model.layers:
                x = block(x)
            if not return_exit_outputs:
                return x
            logits = torch.cat((x, -x), dim=1)
            exits = SimpleNamespace(all_scores=(x[:, 0].sigmoid(),), all_highway_logits=(logits,))
            return SimpleNamespace(logits=logits, exit_outputs=exits)

    student = Encoder(2, 0.7)
    teacher = student.teacher_model = Encoder(0, 0.9)
    batches = [
        {"pixel_values": torch.tensor([[0.5], [0.5]]), "labels": torch.tensor([0, 0])},
        {"pixel_values": torch.tensor([[1.5]]), "labels": torch.tensor([0])},
    ]
    trainer = SimpleNamespace(
        model=student,
        args=SimpleNamespace(device="cpu", output_dir=str(tmp_path)),
        bops_config=SimpleNamespace(num_hidden_layers=2, exit_head_configs=[{"transformer_layer_1_based": 1}]),
        get_eval_dataloader=lambda dataset: dataset,
    )
    monkeypatch.setattr("trainer.bops.compute_bops", lambda *args, **kwargs: {"bops_per_exit_path": {1: 1, 2: 2}})

    *_, qid = SearchStrategy(trainer).search_optimize_thresholds(batches)

    assert teacher.calls == student.calls == len(batches)
    assert student.exit_threshold == 0.7
    assert teacher.exit_threshold == 0.9
    assert qid["layer_0"] == 0.0
    student_rms = (3.0 + 5.0) / 2
    teacher_rms = (1.0 + 3.0) / 2
    expected = math.log((student_rms + 1e-8) / (teacher_rms + 1e-8)) ** 2
    assert math.isclose(qid["layer_1"], expected, rel_tol=1e-12)


def test_exit_metrics_are_spread_over_their_producing_segments():
    result = _spread_head_metric_to_segments(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        exit_layers=[3, 5, 7, 9],
        num_layers=12,
    )
    assert result.tolist() == [1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_reach_mask_requires_all_previous_heads_to_reject():
    scores = torch.tensor(
        [
            [0.9, 0.1, 0.1],
            [0.1, 0.9, 0.1],
            [0.1, 0.1, 0.9],
        ]
    )
    thresholds = torch.tensor([0.5, 0.5, 0.5])
    assert _sequential_reach_mask(scores, thresholds, 2).tolist() == [False, False, True]


def test_reach_mask_treats_score_equal_to_threshold_as_exited():
    scores = torch.tensor([[0.5, 0.1], [0.49, 0.1]])
    thresholds = torch.tensor([0.5, 0.5])

    assert _sequential_reach_mask(scores, thresholds, 1).tolist() == [False, True]


def test_robust_scaling_does_not_collapse_constant_metric_to_zero():
    assert _robust_unit_scale([7.0, 7.0, 7.0]).tolist() == [0.5, 0.5, 0.5]


def test_pareto_solver_can_choose_non_monotonic_layer_options():
    # Layer 0 is more useful per unit compute than layer 1; layer 2 is useful
    # and cheap. The optimum deliberately has no depth-monotonic pattern.
    costs = [[0, 3], [0, 4], [0, 1]]
    utilities = [[0, 8], [0, 7], [0, 3]]
    cost, utility, choices = _solve_bops_constrained_allocation(costs, utilities, budget=4)
    assert cost == 4
    assert utility == 11
    assert choices == [1, 0, 1]


def test_bit_sum_solver_enforces_exact_arithmetic_mean():
    # With four layers and W3..W6, average W4 means an exact total of 16.
    # Layer 0 receives W6 because it has the largest marginal utility, while
    # the remaining layers compensate without violating the hard total.
    costs = [[0, 4, 8, 12]] * 4
    utilities = [
        [0, 8, 12, 16],
        [0, 4, 6, 7],
        [0, 3, 4, 5],
        [0, 2, 3, 4],
    ]

    cost, utility, choices = _solve_bit_sum_constrained_allocation(
        costs,
        utilities,
        bit_options=[3, 4, 5, 6],
        target_total_bits=16,
    )

    bits = [[3, 4, 5, 6][choice] for choice in choices]
    assert sum(bits) == 16
    assert bits == [6, 4, 3, 3]
    assert cost == 16
    assert utility == 20


def test_bit_sum_solver_rejects_infeasible_total():
    try:
        _solve_bit_sum_constrained_allocation(
            [[0, 1], [0, 1]],
            [[0, 1], [0, 1]],
            bit_options=[3, 4],
            target_total_bits=9,
        )
    except ValueError as exc:
        assert "infeasible" in str(exc)
    else:
        raise AssertionError("Expected an infeasible exact-bit constraint to fail")


def test_direct_threshold_search_respects_hard_lower_bound():
    scores = torch.tensor(
        [
            [0.9, 0.8],
            [0.7, 0.5],
            [0.5, 0.4],
            [0.3, 0.2],
        ]
    )
    correct = torch.tensor(
        [
            [True, True, True],
            [True, True, True],
            [False, True, True],
            [False, False, True],
        ]
    )
    pgrs = (~correct).float()

    frontier, selected, metadata = direct_pareto_threshold_search(
        highway_scores=scores,
        correct_predictions=correct,
        pgrs=pgrs,
        head_bops=torch.tensor([1.0, 2.0, 3.0]),
        head_layers=torch.tensor([4.0, 8.0, 12.0]),
        target_acc=0.75,
        current_thresholds=[0.0, 0.0],
        candidates_per_head=3,
        chunk_size=16,
        threshold_min=0.6,
        threshold_max=1.0,
    )

    assert min(selected["thresholds"]) >= 0.6
    assert all(min(row["thresholds"]) >= 0.6 for row in frontier)
    assert metadata["threshold_min"] == 0.6
