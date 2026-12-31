import copy
import types
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from PIL import PngImagePlugin
from torch.utils.data import IterableDataset
from transformers import TrainingArguments

from data.dataset import PNG_METADATA_CHUNK_LIMIT
from quantization.common.fast_infer import sync_fast_infer_to_frozen_state
from quantization.common.utils import _project_qkv
from quantization.erq.erq_modules import QuantLinear
from quantization.erq.erq_quantizer import UniformQuantizer, _uniformly_subsample_rows
from quantization.erq.utils import _capture_cpu_snapshot, _ridge_project
from trainer.callbacks import (
    BackboneFreezingCallback,
    LocalCompileCallback,
    RuntimeIntervalCallback,
    SampleAwareCosineCallback,
    TeacherDistillationScheduleCallback,
    TrainableWeightCacheCallback,
)
from trainer.highway_trainer import HighwayTrainer
from trainer.metrics_exit import _compute_posthoc_sweep_metrics, select_posthoc_early_stop_metric
from maqee.workflows.search_mpq import _evaluate_real_exit_batch1
from models.common.highway_mixin import select_posthoc_exit, vectorized_exit_losses
from models.vit_highway.configuration_highway_vit import ViTHighwayConfig
from models.vit_highway.modeling_highway_vit import ViTHighwayForImageClassification
from trainer.search_strategy import direct_pareto_threshold_search


def _make_quant_linear(features: int = 8) -> QuantLinear:
    module = QuantLinear(
        features,
        features,
        input_quant_params={"n_bits": 4, "channel_wise": False},
        weight_quant_params={"n_bits": 4, "channel_wise": True},
    )
    module.set_quant_state(input_quant=True, weight_quant=True)
    module.train()
    return module


class _TinyIterableDataset(IterableDataset):
    def __iter__(self):
        yield {"input_ids": torch.ones(1)}


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, input_ids):
        return {"loss": input_ids.sum() * self.weight}


class StreamingDataLoaderTest(unittest.TestCase):
    def test_imagenet_png_metadata_limit_accepts_large_icc_profiles(self):
        self.assertGreaterEqual(PngImagePlugin.MAX_TEXT_CHUNK, PNG_METADATA_CHUNK_LIMIT)

    def test_training_loader_prefetches_iterable_data_out_of_order(self):
        with tempfile.TemporaryDirectory(prefix="maqee-loader-test-") as output_dir:
            args = TrainingArguments(
                output_dir=output_dir,
                per_device_train_batch_size=1,
                dataloader_num_workers=1,
                dataloader_prefetch_factor=3,
                max_steps=1,
                remove_unused_columns=False,
                report_to="none",
            )
            trainer = HighwayTrainer(
                model=_TinyModel(),
                args=args,
                train_dataset=_TinyIterableDataset(),
                data_collator=lambda examples: examples,
            )

            loader = trainer.get_train_dataloader()

            self.assertFalse(loader.in_order)
            self.assertEqual(loader.prefetch_factor, 3)


class PosthocExitTest(unittest.TestCase):
    def test_selects_first_eligible_exit_per_sample(self):
        highway_logits = (
            torch.tensor([[10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]),
            torch.tensor([[11.0, 0.0], [21.0, 0.0], [31.0, 0.0]]),
        )
        final_logits = torch.tensor([[12.0, 0.0], [22.0, 0.0], [32.0, 0.0]])
        highway_scores = (
            torch.tensor([0.9, 0.2, 0.1]),
            torch.tensor([0.1, 0.8, 0.3]),
        )

        selected_logits, exit_layers = select_posthoc_exit(
            highway_logits=highway_logits,
            final_logits=final_logits,
            highway_scores=highway_scores,
            thresholds=[0.8, 0.7],
            exit_layers=[4, 8],
            final_layer=12,
        )

        torch.testing.assert_close(
            selected_logits,
            torch.tensor([[10.0, 0.0], [21.0, 0.0], [32.0, 0.0]]),
        )
        torch.testing.assert_close(exit_layers, torch.tensor([4, 8, 12]))

    def test_real_exit_batch1_restores_validation_mode(self):
        model = types.SimpleNamespace(_posthoc_eval_enabled=True)
        args = types.SimpleNamespace(per_device_eval_batch_size=32)
        trainer = types.SimpleNamespace(model=model, args=args)

        def evaluate(**kwargs):
            self.assertFalse(model._posthoc_eval_enabled)
            self.assertEqual(args.per_device_eval_batch_size, 1)
            self.assertEqual(kwargs["metric_key_prefix"], "real_exit_b1")
            return {"real_exit_b1_speed-up": 2.0}

        trainer.evaluate = evaluate
        metrics = _evaluate_real_exit_batch1(trainer, object())

        self.assertEqual(metrics["real_exit_b1_speed-up"], 2.0)
        self.assertTrue(model._posthoc_eval_enabled)
        self.assertEqual(args.per_device_eval_batch_size, 32)


class FrozenWeightCacheTest(unittest.TestCase):
    def test_cache_preserves_input_gradient(self):
        torch.manual_seed(1)
        module = _make_quant_linear()
        sample = torch.randn(4, 8)
        module.input_quantizer.calibrate(sample)
        module.weight_quantizer.calibrate(module.weight)
        module.weight.requires_grad_(False)
        module.bias.requires_grad_(False)

        x_uncached = sample.clone().requires_grad_(True)
        uncached = module(x_uncached)
        uncached.square().sum().backward()
        expected_grad = x_uncached.grad.clone()

        enabled, reset = sync_fast_infer_to_frozen_state(module, torch.device("cpu"))
        self.assertEqual((enabled, reset), (1, 0))
        self.assertTrue(module.fast_infer_enabled)

        x_cached = sample.clone().requires_grad_(True)
        cached = module(x_cached)
        cached.square().sum().backward()

        torch.testing.assert_close(cached, uncached, rtol=0, atol=0)
        torch.testing.assert_close(x_cached.grad, expected_grad, rtol=0, atol=0)
        self.assertIsNone(module.weight.grad)
        self.assertIsNone(module.bias.grad)

    def test_trainable_bias_is_not_cached_and_unfreeze_invalidates(self):
        module = _make_quant_linear()
        module.input_quantizer.calibrate(torch.randn(2, 8))
        module.weight_quantizer.calibrate(module.weight)
        module.weight.requires_grad_(False)
        module.bias.requires_grad_(True)

        enabled, reset = sync_fast_infer_to_frozen_state(module, torch.device("cpu"))
        self.assertEqual(enabled, 0)
        self.assertFalse(module.fast_infer_enabled)

        module.bias.requires_grad_(False)
        enabled, _ = sync_fast_infer_to_frozen_state(module, torch.device("cpu"))
        self.assertEqual(enabled, 1)
        module.weight.requires_grad_(True)
        module.bias.requires_grad_(True)
        _, reset = sync_fast_infer_to_frozen_state(module, torch.device("cpu"))
        self.assertEqual(reset, 1)
        self.assertFalse(module.fast_infer_enabled)

    def test_permanent_freeze_callback_enables_cache(self):
        module = _make_quant_linear()
        module.input_quantizer.calibrate(torch.randn(2, 8))
        module.weight_quantizer.calibrate(module.weight)
        callback = BackboneFreezingCallback(unfreeze_epoch=None, unfreeze_pattern=r"highway")
        args = types.SimpleNamespace(device=torch.device("cpu"))

        callback.on_train_begin(args, types.SimpleNamespace(), types.SimpleNamespace(), model=module)

        self.assertFalse(module.weight.requires_grad)
        self.assertFalse(module.bias.requires_grad)
        self.assertTrue(module.fast_infer_enabled)

    def test_epoch_zero_callback_keeps_trainable_path(self):
        module = _make_quant_linear()
        module.input_quantizer.calibrate(torch.randn(2, 8))
        module.weight_quantizer.calibrate(module.weight)
        callback = BackboneFreezingCallback(unfreeze_epoch=0, unfreeze_pattern=r"highway")
        args = types.SimpleNamespace(device=torch.device("cpu"))

        callback.on_train_begin(args, types.SimpleNamespace(), types.SimpleNamespace(), model=module)

        self.assertTrue(module.weight.requires_grad)
        self.assertTrue(module.bias.requires_grad)
        self.assertFalse(module.fast_infer_enabled)

    def test_freeze_callback_switches_highway_loss_coefficient(self):
        module = _make_quant_linear()
        module.config = types.SimpleNamespace(
            highway_loss_coeff=0.3,
            frozen_highway_loss_coeff=1.0,
        )
        callback = BackboneFreezingCallback(
            unfreeze_step=2,
            unfreeze_pattern=r"highway",
        )
        args = types.SimpleNamespace(device=torch.device("cpu"))
        state = types.SimpleNamespace(global_step=0)

        callback.on_train_begin(args, state, types.SimpleNamespace(), model=module)
        self.assertEqual(module.config.highway_loss_coeff, 1.0)

        state.global_step = 2
        callback.on_step_begin(args, state, types.SimpleNamespace(), model=module)
        self.assertEqual(module.config.highway_loss_coeff, 0.3)


class TrainableWeightCacheTest(unittest.TestCase):
    def test_cache_preserves_outputs_and_accumulated_weight_gradients(self):
        torch.manual_seed(11)
        reference = _make_quant_linear()
        reference.input_quantizer.calibrate(torch.randn(3, 8))
        reference.weight_quantizer.calibrate(reference.weight)
        cached = copy.deepcopy(reference)
        cached.prepare_train_weight_cache()

        reference_inputs = [
            torch.randn(4, 8, requires_grad=True),
            torch.randn(4, 8, requires_grad=True),
        ]
        cached_inputs = [value.detach().clone().requires_grad_(True) for value in reference_inputs]

        reference_outputs = [reference(value) for value in reference_inputs]
        cached_outputs = [cached(value) for value in cached_inputs]
        sum(value.square().mean() for value in reference_outputs).backward()
        sum(value.square().mean() for value in cached_outputs).backward()

        for actual, expected in zip(cached_outputs, reference_outputs):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(cached_inputs, reference_inputs):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)
        torch.testing.assert_close(cached.weight.grad, reference.weight.grad, rtol=0, atol=0)
        torch.testing.assert_close(cached.bias.grad, reference.bias.grad, rtol=0, atol=0)

    def test_optimizer_refresh_updates_cached_value(self):
        torch.manual_seed(12)
        module = _make_quant_linear()
        module.input_quantizer.calibrate(torch.randn(2, 8))
        module.weight_quantizer.calibrate(module.weight)
        callback = TrainableWeightCacheCallback()
        callback.on_train_begin(None, types.SimpleNamespace(), None, model=module)
        before = module._cached_train_qweight.clone()

        module.weight.grad = torch.ones_like(module.weight)
        optimizer = torch.optim.SGD(module.parameters(), lr=0.5)
        optimizer.step()
        callback.on_optimizer_step(None, types.SimpleNamespace(), None, model=module)

        self.assertTrue(module.train_weight_cache_enabled)
        self.assertFalse(torch.equal(module._cached_train_qweight, before))
        expected = module.weight_quantizer(module.weight).detach()
        torch.testing.assert_close(module._cached_train_qweight, expected, rtol=0, atol=0)


class TeacherScheduleTest(unittest.TestCase):
    def test_interval_toggles_teacher_and_scales_active_steps(self):
        callback = TeacherDistillationScheduleCallback(interval=2)
        model = types.SimpleNamespace()

        callback.on_step_begin(None, types.SimpleNamespace(global_step=8), None, model=model)
        self.assertTrue(model._teacher_distill_enabled)
        self.assertEqual(model._teacher_distill_scale, 2.0)

        callback.on_step_begin(None, types.SimpleNamespace(global_step=9), None, model=model)
        self.assertFalse(model._teacher_distill_enabled)
        self.assertEqual(model._teacher_distill_scale, 0.0)


class CompileAndScheduleTest(unittest.TestCase):
    def test_student_compile_dispatch_uses_eager_forward_during_eval(self):
        module = torch.nn.Linear(3, 2)
        eager_forward = module.forward
        compiled_calls = 0

        def fake_compile(fn, **_kwargs):
            def wrapped(*args, **kwargs):
                nonlocal compiled_calls
                compiled_calls += 1
                return fn(*args, **kwargs)

            return wrapped

        callback = LocalCompileCallback(mode="reduce-overhead", cudagraphs=False)
        with mock.patch("torch.compile", side_effect=fake_compile) as compile_mock:
            self.assertTrue(callback._compile_forward(module))
        compile_kwargs = compile_mock.call_args.kwargs
        self.assertEqual(compile_kwargs["options"], {"triton.cudagraphs": False})
        self.assertNotIn("mode", compile_kwargs)

        sample = torch.randn(2, 3)
        module.train()
        torch.testing.assert_close(module(sample), eager_forward(sample))
        module.eval()
        torch.testing.assert_close(module(sample), eager_forward(sample))
        self.assertEqual(compiled_calls, 1)

    def test_runtime_intervals_override_checkpoint_state(self):
        callback = RuntimeIntervalCallback()
        args = types.SimpleNamespace(logging_steps=50, eval_steps=1000, save_steps=1000)
        state = types.SimpleNamespace(logging_steps=100, eval_steps=2500, save_steps=2500)
        callback.on_train_begin(args, state, None)
        self.assertEqual(state.logging_steps, 50)
        self.assertEqual(state.eval_steps, 1000)
        self.assertEqual(state.save_steps, 1000)


class PosthocEarlyStoppingMetricTest(unittest.TestCase):
    def test_vit_validation_emits_compact_single_pass_payload(self):
        config = ViTHighwayConfig(
            image_size=16,
            patch_size=8,
            num_channels=3,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=32,
            num_labels=3,
            position_exits=[1],
            threshold=0.8,
            exit_strategy="confidence",
            highway_type="linear",
        )
        model = ViTHighwayForImageClassification(config).eval()
        model._posthoc_sweep_metrics_enabled = True
        outputs = model(
            pixel_values=torch.randn(2, 3, 16, 16),
            labels=torch.tensor([0, 1]),
        )
        self.assertEqual(len(outputs.logits), 5)
        selected_logits, exit_layer, highway_predictions, highway_scores, final_predictions = outputs.logits
        self.assertEqual(tuple(selected_logits.shape), (2, 3))
        self.assertEqual(tuple(exit_layer.shape), (2,))
        self.assertEqual(tuple(highway_predictions.shape), (2, 1))
        self.assertEqual(tuple(highway_scores.shape), (2, 1))
        self.assertEqual(tuple(final_predictions.shape), (2,))

    def test_selects_lowest_exit_layer_that_reaches_target(self):
        selected = select_posthoc_early_stop_metric(
            thresholds=torch.tensor([0.6, 0.8, 1.0]),
            accuracies=torch.tensor([0.78, 0.791, 0.81]),
            average_exit_layers=torch.tensor([5.0, 8.0, 12.0]),
            target_acc=0.79,
        )
        self.assertEqual(selected["mode"], "target_exit_layer")
        self.assertAlmostEqual(selected["threshold"], 0.8, places=6)
        self.assertAlmostEqual(selected["value"], 8.0)

    def test_falls_back_to_mean_sweep_accuracy_when_target_is_infeasible(self):
        selected = select_posthoc_early_stop_metric(
            thresholds=torch.tensor([0.6, 0.8, 1.0]),
            accuracies=torch.tensor([0.75, 0.77, 0.78]),
            average_exit_layers=torch.tensor([5.0, 8.0, 12.0]),
            target_acc=0.79,
        )
        self.assertEqual(selected["mode"], "mean_accuracy")
        self.assertAlmostEqual(selected["value"], (0.75 + 0.77 + 0.78) / 3, places=6)
        self.assertAlmostEqual(selected["accuracy"], 0.78, places=6)

    def test_compact_sweep_matches_manual_exit_decisions(self):
        metrics = _compute_posthoc_sweep_metrics(
            highway_predictions=torch.tensor([[0, 1], [1, 0], [1, 1], [0, 0]]),
            highway_scores=torch.tensor([[0.9, 0.8], [0.7, 0.9], [0.5, 0.7], [0.4, 0.5]]),
            final_predictions=torch.tensor([0, 1, 1, 1]),
            labels=torch.tensor([0, 1, 1, 0]),
            exit_layers=[4, 8],
            total_layers=12,
            target_acc=0.75,
            threshold_min=0.6,
            threshold_max=1.0,
            threshold_steps=3,
        )
        self.assertEqual(metrics["early_stop_feasible"], 1.0)
        self.assertGreaterEqual(metrics["early_stop_selected_accuracy"], 0.75)
        self.assertTrue(
            any(abs(metrics["early_stop_selected_threshold"] - expected) < 1e-6 for expected in (0.6, 0.8, 1.0))
        )

    def test_sample_aware_cosine_maps_large_batch_to_reference_steps(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
        callback = SampleAwareCosineCallback(
            reference_max_steps=100,
            switch_step=20,
            step_scale=2.0,
            batch_scale=2.0,
        )
        args = types.SimpleNamespace(warmup_steps=10, warmup_ratio=0.0)
        state = types.SimpleNamespace(global_step=20)
        callback.on_train_begin(
            args,
            state,
            None,
            model=types.SimpleNamespace(),
            optimizer=optimizer,
            lr_scheduler=scheduler,
        )
        expected_20 = 0.1 * 2.0 * 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * 10 / 90))).item()
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], expected_20)

        state.global_step = 21
        callback.on_step_end(
            args,
            state,
            None,
            optimizer=optimizer,
            lr_scheduler=scheduler,
        )
        expected_22 = 0.1 * 2.0 * 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * 12 / 90))).item()
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], expected_22)


class SharedQKVTest(unittest.TestCase):
    def test_shared_quantizer_matches_three_independent_calls_and_backward(self):
        torch.manual_seed(2)
        query = _make_quant_linear()
        key = copy.deepcopy(query)
        value = copy.deepcopy(query)
        sample = torch.randn(3, 5, 8)
        query.input_quantizer.calibrate(sample)
        key.input_quantizer.load_state_dict(query.input_quantizer.state_dict())
        value.input_quantizer.load_state_dict(query.input_quantizer.state_dict())

        x_reference = sample.clone().requires_grad_(True)
        reference = (query(x_reference), key(x_reference), value(x_reference))
        sum(t.square().sum() for t in reference).backward()
        reference_grad = x_reference.grad.clone()

        key.input_quantizer = query.input_quantizer
        value.input_quantizer = query.input_quantizer
        attention = types.SimpleNamespace(query=query, key=key, value=value)
        call_count = 0

        def count_calls(_module, _inputs, _output):
            nonlocal call_count
            call_count += 1

        hook = query.input_quantizer.register_forward_hook(count_calls)
        x_shared = sample.clone().requires_grad_(True)
        shared = _project_qkv(attention, x_shared)
        sum(t.square().sum() for t in shared).backward()
        hook.remove()

        self.assertEqual(call_count, 1)
        for actual, expected in zip(shared, reference):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(x_shared.grad, reference_grad, rtol=0, atol=0)

    def test_frozen_qkv_uses_single_fused_projection(self):
        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.query = _make_quant_linear()
                self.key = copy.deepcopy(self.query)
                self.value = copy.deepcopy(self.query)

        torch.manual_seed(5)
        attention = Attention()
        sample = torch.randn(3, 5, 8)
        attention.query.input_quantizer.calibrate(sample)
        attention.key.input_quantizer = attention.query.input_quantizer
        attention.value.input_quantizer = attention.query.input_quantizer
        for projection in (attention.query, attention.key, attention.value):
            projection.weight_quantizer.calibrate(projection.weight)
            projection.weight.requires_grad_(False)
            projection.bias.requires_grad_(False)

        reference_input = sample.clone().requires_grad_(True)
        reference = tuple(projection(reference_input) for projection in (attention.query, attention.key, attention.value))
        sum(value.square().sum() for value in reference).backward()
        reference_grad = reference_input.grad.clone()

        enabled, _ = sync_fast_infer_to_frozen_state(attention, torch.device("cpu"))
        self.assertEqual(enabled, 3)
        self.assertTrue(hasattr(attention, "_cached_qkv_weight"))

        fused_input = sample.clone().requires_grad_(True)
        fused = _project_qkv(attention, fused_input)
        sum(value.square().sum() for value in fused).backward()

        for actual, expected in zip(fused, reference):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(fused_input.grad, reference_grad, rtol=1e-6, atol=1e-6)

    def test_trainable_cached_qkv_fusion_preserves_parameter_gradients(self):
        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.query = _make_quant_linear()
                self.key = copy.deepcopy(self.query)
                self.value = copy.deepcopy(self.query)

        torch.manual_seed(13)
        reference = Attention()
        sample = torch.randn(3, 5, 8)
        reference.query.input_quantizer.calibrate(sample)
        reference.key.input_quantizer = reference.query.input_quantizer
        reference.value.input_quantizer = reference.query.input_quantizer
        for projection in (reference.query, reference.key, reference.value):
            projection.weight_quantizer.calibrate(projection.weight)
        fused = copy.deepcopy(reference)
        for projection in (fused.query, fused.key, fused.value):
            projection.prepare_train_weight_cache()

        reference_input = sample.clone().requires_grad_(True)
        reference_outputs = _project_qkv(reference, reference_input)
        sum(value.square().sum() for value in reference_outputs).backward()

        fused_input = sample.clone().requires_grad_(True)
        fused_outputs = _project_qkv(fused, fused_input)
        sum(value.square().sum() for value in fused_outputs).backward()

        for actual, expected in zip(fused_outputs, reference_outputs):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(fused_input.grad, reference_input.grad, rtol=1e-6, atol=1e-6)
        for actual, expected in zip(
            (fused.query, fused.key, fused.value),
            (reference.query, reference.key, reference.value),
        ):
            torch.testing.assert_close(actual.weight.grad, expected.weight.grad, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(actual.bias.grad, expected.bias.grad, rtol=1e-6, atol=1e-6)



class VectorizedExitLossTest(unittest.TestCase):
    def test_matches_exit_loop_outputs_and_gradients(self):
        torch.manual_seed(6)
        exits, batch, classes = 4, 9, 7
        scores = torch.rand(exits, batch)
        labels = torch.randint(classes, (batch,))
        teacher = torch.randn(batch, classes)
        thresholds = torch.tensor([0.2, 0.45, 0.7, 0.9])

        reference_logits = torch.randn(exits, batch, classes, requires_grad=True)
        cumulative = torch.zeros(batch, dtype=torch.bool)
        reference_ce = []
        reference_kl = []
        for index in range(exits):
            cumulative |= scores[index] >= thresholds[index] * 1.1
            active = ~cumulative
            if active.any():
                student = reference_logits[index, active].float()
                reference_ce.append(F.cross_entropy(student, labels[active], reduction="mean"))
                reference_kl.append(
                    F.kl_div(
                        F.log_softmax(student, dim=-1),
                        F.softmax(teacher[active].float(), dim=-1),
                        reduction="none",
                    )
                    .sum(dim=-1)
                    .mean()
                )
            else:
                reference_ce.append(reference_logits[index].sum() * 0.0)
                reference_kl.append(reference_logits[index].sum() * 0.0)
        reference_loss = torch.stack(reference_ce).sum() + torch.stack(reference_kl).sum()
        reference_loss.backward()

        actual_logits = reference_logits.detach().clone().requires_grad_(True)
        actual_ce, actual_kl, _ = vectorized_exit_losses(
            logits=actual_logits,
            scores=scores,
            labels=labels,
            thresholds=thresholds,
            label_smoothing=0.0,
            teacher_logits=teacher,
        )
        actual_loss = actual_ce.sum() + actual_kl.sum()
        actual_loss.backward()

        torch.testing.assert_close(actual_ce, torch.stack(reference_ce), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(actual_kl, torch.stack(reference_kl), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(actual_logits.grad, reference_logits.grad, rtol=1e-6, atol=1e-6)


class DirectThresholdSearchTest(unittest.TestCase):
    def test_minimizes_bops_under_accuracy_constraint(self):
        scores = torch.tensor(
            [
                [0.9, 0.8],
                [0.9, 0.2],
                [0.6, 0.8],
                [0.6, 0.2],
                [0.3, 0.8],
                [0.3, 0.2],
                [0.1, 0.8],
                [0.1, 0.2],
            ]
        )
        # Columns are exit-0, exit-1 and final correctness.
        correct = torch.tensor(
            [
                [1, 1, 1],
                [1, 0, 1],
                [0, 1, 1],
                [0, 0, 1],
                [0, 1, 1],
                [0, 0, 1],
                [0, 1, 1],
                [0, 0, 1],
            ],
            dtype=torch.bool,
        )
        pgrs = (~correct).float()
        frontier, selected, metadata = direct_pareto_threshold_search(
            highway_scores=scores,
            correct_predictions=correct,
            pgrs=pgrs,
            head_bops=torch.tensor([1.0, 2.0, 3.0]),
            head_layers=torch.tensor([4.0, 8.0, 12.0]),
            target_acc=0.875,
            current_thresholds=[0.8, 0.8],
            candidates_per_head=5,
            chunk_size=16,
        )

        self.assertGreater(len(frontier), 0)
        self.assertTrue(metadata["target_met"])
        self.assertGreaterEqual(selected["acc"], 0.875)
        feasible_bops = [row["bops"] for row in frontier if row["acc"] >= 0.875]
        self.assertAlmostEqual(selected["bops"], min(feasible_bops))

    def test_reports_oracle_infeasibility(self):
        scores = torch.rand(6, 2)
        correct = torch.zeros(6, 3, dtype=torch.bool)
        pgrs = torch.ones(6, 3)
        _, selected, metadata = direct_pareto_threshold_search(
            highway_scores=scores,
            correct_predictions=correct,
            pgrs=pgrs,
            head_bops=torch.tensor([1.0, 2.0, 3.0]),
            head_layers=torch.tensor([4.0, 8.0, 12.0]),
            target_acc=0.5,
            current_thresholds=[0.8, 0.8],
            candidates_per_head=3,
            chunk_size=16,
        )
        self.assertFalse(metadata["target_feasible_by_oracle"])
        self.assertFalse(metadata["target_met"])
        self.assertEqual(selected["acc"], 0.0)


class CalibrationAndRidgeTest(unittest.TestCase):
    def test_calibration_subsampling_is_bounded_and_uniform(self):
        x = torch.arange(60).reshape(3, 20)
        sampled = _uniformly_subsample_rows(x, max_values=15)
        self.assertLessEqual(sampled.numel(), 15)
        torch.testing.assert_close(sampled, x[:, ::4])

    def test_activation_snapshot_reuses_identical_qkv_input(self):
        source = torch.randn(2, 3)
        snapshot_cache = {}
        query_snapshot = _capture_cpu_snapshot(source, snapshot_cache)
        key_snapshot = _capture_cpu_snapshot(source, snapshot_cache)
        value_snapshot = _capture_cpu_snapshot(source, snapshot_cache)

        self.assertIs(query_snapshot, key_snapshot)
        self.assertIs(query_snapshot, value_snapshot)

    def test_vectorized_channel_calibration_matches_per_channel(self):
        torch.manual_seed(3)
        x = torch.randn(12, 17)
        vectorized = UniformQuantizer(n_bits=4, channel_wise=True)
        per_channel = UniformQuantizer(n_bits=4, channel_wise=False)
        delta, zero_point = vectorized.init_quantization_scale(x, channel_wise=True)
        expected = [per_channel.get_quantization_params(row, channel_wise=False) for row in x]
        expected_delta = torch.stack([item[0] for item in expected])
        expected_zero_point = torch.stack([item[1] for item in expected])
        torch.testing.assert_close(delta.flatten(), expected_delta, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(zero_point.flatten(), expected_zero_point, rtol=0, atol=0)

    def test_ridge_project_matches_direct_reference(self):
        torch.manual_seed(4)
        a = torch.randn(64, 12)
        y = torch.randn(64, 7)
        regularization = 0.25
        actual = _ridge_project(a, y, regularization)
        gram = a.T @ a + regularization * torch.eye(a.shape[1])
        expected = torch.linalg.solve(gram, a.T @ y)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
