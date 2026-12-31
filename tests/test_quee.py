from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

from maqee.workflows.train_quee import _layer_distribution, _maqee_path_bops, _vit_block_flops, _vit_fixed_bitops
from quantization.quee import (
    ClusteredErrorTargets,
    QuEEPath,
    QuEEPredictorBank,
    QuEERouter,
    enumerate_quee_paths,
    path_costs,
)


def test_paths_are_nonincreasing_and_prefix_complete():
    paths = enumerate_quee_paths([6, 8], 4)

    assert len(paths) == 10
    assert QuEEPath((8, 8, 6, 6)) in paths
    assert all(all(right <= left for left, right in zip(path.bits, path.bits[1:])) for path in paths)
    for path in paths:
        for length in range(1, len(path.bits)):
            assert QuEEPath(path.bits[:length]) in paths


def test_path_encoding_and_normalized_cost_follow_paper_equation():
    paths = [QuEEPath((8,)), QuEEPath((8, 6)), QuEEPath((8, 8, 6))]
    costs = path_costs(paths, [1.0, 2.0, 3.0], maximum_bit=8)

    assert paths[-1].encode(3).tolist() == [8.0, 8.0, 6.0, 3.0]
    assert torch.allclose(costs, torch.tensor([8 / 48, 20 / 48, 42 / 48]))

    fixed_costs = path_costs(paths, [1.0, 2.0, 3.0], maximum_bit=8, fixed_bitops=16)
    assert torch.allclose(fixed_costs, torch.tensor([24 / 64, 36 / 64, 58 / 64]))


def test_mixed_path_bits_map_to_the_corresponding_vit_blocks():
    distribution = _layer_distribution(
        QuEEPath((8, 8, 6)),
        [4, 6, 8, 10, 12],
    )

    assert distribution == [8, 8, 8, 8, 8, 8, 6, 6, 6, 6, 6, 6]


def test_quee_path_bops_delegate_to_maqee_accounting():
    paths = [QuEEPath((8,)), QuEEPath((8, 6))]

    def make_config(model, w_bits, a_bits, image_processor):
        del model, image_processor
        assert w_bits == a_bits
        return SimpleNamespace(
            transformer_layer_bits=list(zip(w_bits, a_bits, strict=True)),
            exit_head_configs=[{"transformer_layer_1_based": 1, "bits": (0, 0)}],
            final_classifier_bits=(0, 0),
        )

    def calculate(model, config, exit_counts, is_early_exit_model):
        del model
        assert is_early_exit_model
        exit_layer = next(iter(exit_counts))
        layer_bops = sum(w * a for w, a in config.transformer_layer_bits[:exit_layer])
        head_bops = sum(
            w * a
            for head in config.exit_head_configs
            if head["transformer_layer_1_based"] <= exit_layer
            for w, a in [head["bits"]]
        )
        final_bops = 0 if exit_layer < 2 else config.final_classifier_bits[0] * config.final_classifier_bits[1]
        return {"avg_bops_per_sample": layer_bops + head_bops + final_bops}

    with (
        patch("maqee.workflows.train_quee.create_bops_config_from_model", side_effect=make_config),
        patch("maqee.workflows.train_quee.compute_bops", side_effect=calculate),
    ):
        bops = _maqee_path_bops(object(), paths, [1, 2], image_processor=None)

    assert torch.equal(bops, torch.tensor([128.0, 200.0], dtype=torch.float64))


def test_vit_block_flops_cover_every_exit_and_final_block():
    class Config:
        image_size = 224
        patch_size = 16
        hidden_size = 32
        intermediate_size = 64
        num_channels = 3
        num_labels = 100

    class Model:
        config = Config()

    block_flops = _vit_block_flops(Model(), [4, 6, 8, 10, 12])

    assert len(block_flops) == 5
    assert all(value > 0 for value in block_flops)
    assert block_flops[0] > block_flops[1]
    assert _vit_fixed_bitops(Model()) > 0


def test_clustered_targets_recover_easy_and_hard_probability_regions():
    probabilities = torch.tensor(
        [
            [[0.99, 0.01]],
            [[0.98, 0.02]],
            [[0.55, 0.45]],
            [[0.45, 0.55]],
        ]
    )
    labels = torch.tensor([0, 0, 1, 0])

    clustered = ClusteredErrorTargets.fit(
        probabilities,
        labels,
        num_clusters=2,
        n_init=2,
        max_iter=20,
        seed=3,
    )
    targets = clustered.targets(probabilities)

    assert targets[:2].max() == 0
    assert targets[2:].min() == 1


def test_router_can_choose_exit_or_lower_precision_continuation():
    paths = enumerate_quee_paths([6, 8], 2)
    bank = QuEEPredictorBank(num_classes=2, num_blocks=2, embedding_dim=2, hidden_dim=4)

    def fake_predict(gate_index, current, previous, candidates):
        del gate_index, current, previous
        # Prefer the current exit when lambda is large, but continuation when
        # error dominates. Candidate order is [(8,), (8,6), (8,8)].
        values = {
            (8,): 0.4,
            (8, 6): 0.05,
            (8, 8): 0.01,
        }
        return torch.tensor([[values[path.bits] for path in candidates]]).repeat(2, 1)

    bank.predict = fake_predict
    costs = path_costs(paths, [1.0, 1.0], maximum_bit=8)
    probabilities = torch.tensor(
        [
            [[0.9, 0.1], [0.8, 0.2], [0.95, 0.05]],
            [[0.4, 0.6], [0.7, 0.3], [0.1, 0.9]],
        ]
    )
    router = QuEERouter(paths, bank, costs)

    accuracy_first = router.route(probabilities, cost_importance=0.0)
    cost_first = router.route(probabilities, cost_importance=10.0)

    assert [paths[index].bits for index in accuracy_first["selected_path"].tolist()] == [(8, 8), (8, 8)]
    assert [paths[index].bits for index in cost_first["selected_path"].tolist()] == [(8,), (8,)]


def test_predictor_bank_trains_all_gates_on_cluster_error_targets():
    torch.manual_seed(4)
    paths = enumerate_quee_paths([6, 8], 3)
    probabilities = torch.softmax(torch.randn(12, len(paths), 3), dim=-1)
    targets = torch.rand(12, len(paths))
    bank = QuEEPredictorBank(num_classes=3, num_blocks=3, embedding_dim=2, hidden_dim=4)

    losses = bank.fit_predictors(
        probabilities,
        targets,
        paths,
        epochs=1,
        batch_size=8,
        learning_rate=1.0e-3,
        device="cpu",
    )
    test_rmses = bank.evaluate_predictors(
        probabilities,
        targets,
        paths,
        batch_size=8,
        device="cpu",
    )

    assert len(losses) == 2
    assert torch.isfinite(torch.tensor(losses)).all()
    assert len(test_rmses) == 2
    assert torch.isfinite(torch.tensor(test_rmses)).all()
    assert all(rmse >= 0 for rmse in test_rmses)
