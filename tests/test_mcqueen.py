from __future__ import annotations

import pytest
import torch
from torch import nn

from args.quant_args import QuantArguments
from maqee.workflows.train_mcqueen import _assert_label_mapping
from models.common.highway_mixin import select_posthoc_exit
from quantization.erq.erq_modules import QuantLinear, QuantMatMul
from quantization.mcqueen import McQueenTrainer, PDQQuantizer, convert_erq_to_mcqueen, merge_masked_gradients
from trainer.metrics_exit import _compute_posthoc_sweep_metrics


def test_imagenet_label_compatibility_requires_exact_index_order():
    _assert_label_mapping(["tench", "goldfish"], {0: "tench", 1: "goldfish"})

    with pytest.raises(ValueError, match="label ordering"):
        _assert_label_mapping(["tench", "goldfish"], {0: "goldfish", 1: "tench"})
    with pytest.raises(ValueError, match="class counts"):
        _assert_label_mapping(["tench", "goldfish"], {0: "tench"})


def test_pdq_has_gradients_for_precision_scale_and_threshold():
    quantizer = PDQQuantizer(initial_bits=6.0, initial_step=0.1, min_bits=2.0, max_bits=8.0)
    x = torch.linspace(-1.0, 1.0, 33, requires_grad=True)

    quantizer(x).square().mean().backward()

    assert x.grad is not None
    assert quantizer.precision.grad is not None
    assert quantizer.log_alpha.grad is not None
    assert quantizer.log_beta.grad is not None
    assert torch.isfinite(quantizer.precision.grad)


def test_pdq_precision_can_recover_after_raw_value_crosses_upper_bound():
    quantizer = PDQQuantizer(initial_bits=8.0, initial_step=0.1, min_bits=2.0, max_bits=8.0)
    with torch.no_grad():
        quantizer.precision.fill_(8.1)

    quantizer.effective_precision.backward()

    assert quantizer.effective_precision.item() == 8.0
    assert quantizer.precision.grad.item() == 1.0


def test_gradient_mask_keeps_only_sign_agreement():
    final = torch.tensor([1.0, -2.0, 3.0, 0.0])
    exit_grad = torch.tensor([4.0, 5.0, -6.0, 7.0])
    regularizer = torch.tensor([0.5, 0.5, 0.5, 0.5])

    merged = merge_masked_gradients(final, exit_grad, regularizer)

    assert torch.equal(merged, torch.tensor([5.5, -1.5, 3.5, 0.5]))


def test_adaptive_budget_multiplier_increases_over_budget_and_decreases_under_budget():
    increased = McQueenTrainer.next_budget_multiplier(0.25, 3.0, dual_lr=0.01, maximum=20.0)
    decreased = McQueenTrainer.next_budget_multiplier(increased, -2.0, dual_lr=0.01, maximum=20.0)

    assert increased == 0.28
    assert decreased == 0.26
    assert McQueenTrainer.next_budget_multiplier(19.99, 3.0, dual_lr=0.01, maximum=20.0) == 20.0
    assert McQueenTrainer.next_budget_multiplier(0.01, -3.0, dual_lr=0.01, maximum=20.0) == 0.0


def test_budget_regularizer_gradient_points_toward_four_bit_target_from_both_sides():
    over_budget = torch.tensor(0.5, requires_grad=True)
    under_budget = torch.tensor(-0.5, requires_grad=True)

    McQueenTrainer.budget_regularizer(over_budget, gamma=3.0, rho=0.25).backward()
    McQueenTrainer.budget_regularizer(under_budget, gamma=3.0, rho=0.25).backward()

    assert over_budget.grad.item() > 0
    assert under_budget.grad.item() < 0


def test_adaptive_budget_dynamics_converge_to_four_bits():
    precision = torch.nn.Parameter(torch.tensor(8.0))
    optimizer = torch.optim.Adam([precision], lr=3.0e-3)
    gamma = 0.25

    for _ in range(4000):
        effective_precision = precision.clamp(2.0, 8.0)
        relative_error = (effective_precision / 4.0).square() - 1.0
        gamma = McQueenTrainer.next_budget_multiplier(
            gamma,
            float(relative_error.detach()),
            dual_lr=1.0e-2,
            maximum=20.0,
        )
        regularizer = McQueenTrainer.budget_regularizer(relative_error, gamma=gamma, rho=0.25)
        optimizer.zero_grad(set_to_none=True)
        regularizer.backward()
        optimizer.step()
        with torch.no_grad():
            precision.clamp_(2.0, 8.0)

    assert abs(float(precision.detach()) - 4.0) < 0.01
    assert gamma > 0.25


def test_mcqueen_budget_tightens_then_holds_at_four_bits():
    schedule = [
        McQueenTrainer.scheduled_target_bits(
            step,
            100,
            start_bits=8.0,
            target_bits=4.0,
            warmup_ratio=0.1,
            tighten_ratio=0.7,
        )
        for step in (0, 10, 45, 80, 100)
    ]

    assert schedule == [8.0, 8.0, 6.0, 4.0, 4.0]


def test_erq_conversion_tracks_differentiable_bops_and_hardens():
    layer = QuantLinear(
        4,
        3,
        input_quant_params={"n_bits": 8},
        weight_quant_params={"n_bits": 8, "channel_wise": True},
    )
    layer.set_quant_state(input_quant=True, weight_quant=True)
    _ = layer(torch.randn(2, 5, 4))

    model = nn.Sequential(layer)
    controller = convert_erq_to_mcqueen(model, min_bits=2.0, max_bits=8.0)
    output = model(torch.randn(2, 5, 4))
    loss = output.square().mean() + controller.target_bops_loss(target_bits=4.0)
    loss.backward()

    assert len(controller.entries) == 1
    assert controller.expected_bops().item() > 0
    assert controller.normalized_bops().item() > 0
    assert controller.precision_parameters()
    shift = controller.project_to_budget(target_bits=4.0)
    assert shift > 0
    assert controller.rounded_normalized_bops() <= (4.0 / 32.0) ** 2
    hardened = controller.harden()
    assert hardened
    assert all(2 <= bit <= 8 for bit in hardened.values())
    assert not controller.precision_parameters()
    controller.close()


def test_projection_uses_effective_precision_when_raw_value_exceeds_maximum():
    layer = QuantLinear(
        4,
        3,
        input_quant_params={"n_bits": 8},
        weight_quant_params={"n_bits": 8, "channel_wise": True},
    )
    layer.set_quant_state(input_quant=True, weight_quant=True)
    _ = layer(torch.randn(2, 5, 4))
    model = nn.Sequential(layer)
    controller = convert_erq_to_mcqueen(model, min_bits=2.0, max_bits=8.0)
    _ = model(torch.randn(2, 5, 4))
    with torch.no_grad():
        for parameter in controller.precision_parameters():
            parameter.fill_(8.04)

    controller.project_to_budget(target_bits=4.0)
    hardened = controller.harden()

    assert set(hardened.values()) == {4}
    assert controller.rounded_normalized_bops() == (4.0 / 32.0) ** 2
    controller.close()


def test_controller_projects_raw_precision_back_into_supported_range():
    layer = QuantLinear(
        4,
        3,
        input_quant_params={"n_bits": 8},
        weight_quant_params={"n_bits": 8},
    )
    layer.set_quant_state(input_quant=True, weight_quant=True)
    _ = layer(torch.randn(2, 4))
    controller = convert_erq_to_mcqueen(nn.Sequential(layer))
    parameters = controller.precision_parameters()
    with torch.no_grad():
        parameters[0].fill_(13.0)
        parameters[1].fill_(1.0)

    controller.clamp_precisions_()

    assert parameters[0].item() == 8.0
    assert parameters[1].item() == 2.0
    controller.close()


def test_attention_probability_operand_uses_unsigned_pdq():
    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.matmul2 = QuantMatMul({"n_bits": 8, "log_quant": True})

        def forward(self, probabilities, values):
            return self.matmul2(probabilities, values)

    model = Attention()
    model.matmul2.set_quant_state(input_quant=True)
    probabilities = torch.softmax(torch.randn(2, 3, 4, 4), dim=-1)
    values = torch.randn(2, 3, 4, 5)
    _ = model(probabilities, values)

    controller = convert_erq_to_mcqueen(model)

    assert not model.matmul2.quantizer_A.signed
    assert model.matmul2.quantizer_B.signed
    assert model.matmul2.quantizer_A.alpha.item() < 0.01
    controller.close()


def test_patience_exit_requires_consecutive_agreement():
    # Sample 0 agrees at exits 1/2 and exits at layer 4. Sample 1 changes
    # prediction and falls through to the final layer.
    highway_logits = (
        torch.tensor([[5.0, 0.0], [5.0, 0.0]]),
        torch.tensor([[4.0, 0.0], [0.0, 5.0]]),
        torch.tensor([[3.0, 0.0], [5.0, 0.0]]),
    )
    highway_scores = tuple(torch.tensor([0.99, 0.99]) for _ in highway_logits)
    final_logits = torch.tensor([[0.0, 6.0], [0.0, 6.0]])

    selected, layers = select_posthoc_exit(
        highway_logits=highway_logits,
        final_logits=final_logits,
        highway_scores=highway_scores,
        thresholds=[0.9, 0.9, 0.9],
        exit_layers=[2, 4, 6],
        final_layer=8,
        patience=2,
    )

    assert layers.tolist() == [4, 8]
    assert selected.argmax(dim=-1).tolist() == [0, 1]


def test_metric_sweep_respects_patience():
    metrics = _compute_posthoc_sweep_metrics(
        highway_predictions=torch.tensor([[0, 0, 0], [0, 1, 0]]),
        highway_scores=torch.full((2, 3), 0.99),
        final_predictions=torch.tensor([1, 1]),
        labels=torch.tensor([0, 1]),
        exit_layers=[2, 4, 6],
        total_layers=8,
        target_acc=0.5,
        threshold_min=0.9,
        threshold_max=0.9,
        threshold_steps=1,
        patience=2,
    )

    assert metrics["early_stop_selected_accuracy"] == 1.0


def test_mcqueen_rejects_negative_stage_epochs():
    try:
        QuantArguments(
            w_bits=8,
            a_bits=8,
            w_precision_distribution="8,8",
            a_precision_distribution="8,8",
            mcqueen_enabled=True,
            mcqueen_ee_epochs=-1,
        )
    except ValueError as error:
        assert "epoch counts" in str(error)
    else:
        raise AssertionError("Negative McQueen stage epochs must be rejected")
