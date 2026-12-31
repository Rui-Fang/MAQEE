from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file as save_safetensors

from maqee.quant.stage_transition import (
    MpqCheckpointSource,
    MpqWarmStart,
    QuantCheckpointSource,
    _recalibrate_changed_weight_quantizers,
    _recalibrate_input_quantizers,
    _synchronize_shared_qkv_input_quantizers,
    materialize_mpq_stage,
    materialize_spq_stage,
    resolve_mpq_trainer_checkpoint,
    write_mpq_stage_manifest,
)
from maqee.workflows.search_mpq import (
    _evaluate_fixed_threshold_stage,
    _finalize_deployment_selection,
    _persist_threshold_policy,
)
from quantization.erq.erq_quantizer import UniformQuantizer
from utils.mpq import load_prev_checkpoint_excluding_changed


class _DummyInputQuantizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("inited", torch.zeros(1, dtype=torch.uint8))
        self.register_buffer("delta", torch.zeros(1))


class _DummyQuantLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_quantizer = _DummyInputQuantizer()


class _DummyHighwayModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.quant_layer = _DummyQuantLayer()
        self.calibration_inputs = []

    def early_exit_disabled(self):
        return nullcontext()

    def forward_for_calibration(self, pixel_values, labels):
        self.calibration_inputs.append(pixel_values.detach().cpu().clone())
        self.quant_layer.input_quantizer.delta.copy_(pixel_values.mean().reshape(1))
        self.quant_layer.input_quantizer.inited.fill_(1)
        return pixel_values


class _DummyQuantizationManager:
    def __init__(self, model):
        self.model = model
        self.calib_data = torch.full((4, 3), 5.0)
        self.calib_target = torch.arange(4)
        self.device = torch.device("cpu")
        self.apply_calls = 0
        self.load_calls = 0
        self.requantize_calls = 0

    def apply_quantization(self, **kwargs):
        self.apply_calls += 1
        return self.model

    def load_quantized_model(self, fp_model, state_dict, quant_args):
        self.load_calls += 1
        return self.model

    def re_quantize_model(self, *args, **kwargs):
        self.requantize_calls += 1
        return self.model


class ExplicitActivationRecalibrationTest(unittest.TestCase):
    def test_uses_fixed_manager_batch_and_restores_mode(self):
        model = _DummyHighwayModel()
        model.train()
        fixed_batch = torch.full((4, 3), 7.0)
        manager = SimpleNamespace(
            calib_data=fixed_batch,
            calib_target=torch.arange(4),
            device=torch.device("cpu"),
        )

        _recalibrate_input_quantizers(
            model=model,
            quantization_manager=manager,
            training_args=SimpleNamespace(device=torch.device("cpu")),
            reset_modules=["quant_layer"],
        )

        self.assertTrue(model.training)
        self.assertEqual(len(model.calibration_inputs), 1)
        self.assertTrue(torch.equal(model.calibration_inputs[0], fixed_batch))
        self.assertEqual(model.quant_layer.input_quantizer.inited.item(), 1)
        self.assertEqual(model.quant_layer.input_quantizer.delta.item(), 7.0)

    def test_skips_forward_when_nothing_was_reset(self):
        model = _DummyHighwayModel()
        manager = SimpleNamespace(
            calib_data=torch.ones(2, 3),
            calib_target=torch.arange(2),
            device=torch.device("cpu"),
        )

        _recalibrate_input_quantizers(
            model=model,
            quantization_manager=manager,
            training_args=SimpleNamespace(device=torch.device("cpu")),
            reset_modules=[],
        )

        self.assertEqual(model.calibration_inputs, [])

    def test_shared_qkv_inactive_buffers_are_synchronized(self):
        class Projection(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.input_quantizer = _DummyInputQuantizer()
                self._share_qkv_input_quant = True

        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.query = Projection()
                self.key = Projection()
                self.value = Projection()

        class Model(_DummyHighwayModel):
            def __init__(self):
                super().__init__()
                self.attention = Attention()

            def forward_for_calibration(self, pixel_values, labels):
                quantizer = self.attention.query.input_quantizer
                quantizer.delta.copy_(pixel_values.mean().reshape(1))
                quantizer.inited.fill_(1)
                return pixel_values

        model = Model()
        manager = SimpleNamespace(
            calib_data=torch.full((2, 3), 9.0),
            calib_target=torch.arange(2),
            device=torch.device("cpu"),
        )
        reset_modules = [
            "attention.query",
            "attention.key",
            "attention.value",
        ]

        _recalibrate_input_quantizers(
            model=model,
            quantization_manager=manager,
            training_args=SimpleNamespace(device=torch.device("cpu")),
            reset_modules=reset_modules,
        )

        quantizers = [
            model.attention.query.input_quantizer,
            model.attention.key.input_quantizer,
            model.attention.value.input_quantizer,
        ]
        self.assertEqual([q.inited.item() for q in quantizers], [1, 1, 1])
        self.assertEqual([q.delta.item() for q in quantizers], [9.0, 9.0, 9.0])

    def test_shared_qkv_qparams_have_equal_values_but_independent_storage(self):
        class Projection(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.input_quantizer = UniformQuantizer(
                    n_bits=4,
                    channel_wise=False,
                    is_act=True,
                )
                self._share_qkv_input_quant = True

        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.query = Projection()
                self.key = Projection()
                self.value = Projection()

        attention = Attention()
        attention.query.input_quantizer.calibrate(torch.randn(8, 16))

        _synchronize_shared_qkv_input_quantizers(attention)

        quantizers = [
            attention.query.input_quantizer,
            attention.key.input_quantizer,
            attention.value.input_quantizer,
        ]
        for name in ("delta", "zero_point"):
            tensors = [getattr(quantizer, name) for quantizer in quantizers]
            self.assertTrue(torch.equal(tensors[0], tensors[1]))
            self.assertTrue(torch.equal(tensors[0], tensors[2]))
            self.assertEqual(len({tensor.data_ptr() for tensor in tensors}), 3)

        with tempfile.TemporaryDirectory() as temp:
            save_safetensors(
                attention.state_dict(),
                str(Path(temp) / "shared_qkv.safetensors"),
            )


class MpqMaterializationRoutingTest(unittest.TestCase):
    def _materialize(
        self,
        *,
        manager,
        checkpoint_source=None,
        post_erq_recalibration=True,
        re_quantize_behavior="recover_all",
        warm_start=MpqWarmStart(),
    ):
        return materialize_mpq_stage(
            base_fp_model=_DummyHighwayModel(),
            quantization_manager=manager,
            current_stage_quant_args=SimpleNamespace(
                post_erq_recalibration=post_erq_recalibration,
                re_quantize_behavior=re_quantize_behavior,
            ),
            stage_output_dir="unused",
            training_args=SimpleNamespace(device=torch.device("cpu")),
            quant_args=SimpleNamespace(),
            next_stage_bitwidth=[4],
            layer_bank=None,
            warm_start=warm_start,
            checkpoint_source=checkpoint_source,
        )

    def test_exact_checkpoint_load_skips_erq_and_recalibration(self):
        model = _DummyHighwayModel()
        manager = _DummyQuantizationManager(model)
        source = MpqCheckpointSource(
            state_dict=model.state_dict(),
            path="checkpoint-3000",
            purpose="trainer_resume",
        )

        result = self._materialize(manager=manager, checkpoint_source=source)

        self.assertIs(result, model)
        self.assertEqual(manager.load_calls, 1)
        self.assertEqual(manager.apply_calls, 0)
        self.assertEqual(model.calibration_inputs, [])

    def test_fresh_layout_runs_erq_then_fixed_recalibration(self):
        model = _DummyHighwayModel()
        manager = _DummyQuantizationManager(model)

        result = self._materialize(manager=manager)

        self.assertIs(result, model)
        self.assertEqual(manager.apply_calls, 1)
        self.assertEqual(manager.load_calls, 0)
        self.assertEqual(len(model.calibration_inputs), 1)
        self.assertTrue(torch.equal(model.calibration_inputs[0], manager.calib_data))

    def test_fresh_layout_can_skip_post_erq_recalibration(self):
        model = _DummyHighwayModel()
        manager = _DummyQuantizationManager(model)

        result = self._materialize(
            manager=manager,
            post_erq_recalibration=False,
        )

        self.assertIs(result, model)
        self.assertEqual(manager.apply_calls, 1)
        self.assertEqual(manager.load_calls, 0)
        self.assertEqual(model.calibration_inputs, [])

    @patch("maqee.quant.stage_transition._warm_start_unchanged_modules")
    def test_fp_anchor_does_not_load_previous_stage_state(self, warm_start_mock):
        model = _DummyHighwayModel()
        manager = _DummyQuantizationManager(model)
        warm_start = MpqWarmStart(
            state_dict={"anchor": torch.ones(1)},
            bitwidth=[4],
        )

        result = self._materialize(
            manager=manager,
            re_quantize_behavior="fp_anchor",
            warm_start=warm_start,
        )

        self.assertIs(result, model)
        warm_start_mock.assert_not_called()


class MpqCheckpointResolutionTest(unittest.TestCase):
    @staticmethod
    def _write_complete_checkpoint(path: Path):
        path.mkdir(parents=True)
        for name in ("model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt"):
            (path / name).write_bytes(b"test")

    def test_resolves_matching_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp) / "mpq_round_0"
            checkpoint = stage / "checkpoint-3000"
            self._write_complete_checkpoint(checkpoint)
            write_mpq_stage_manifest(
                stage_output_dir=str(stage),
                round_index=0,
                w_bits=[4, 4],
                a_bits=4,
                quantization_approach="erq",
            )

            resolved = resolve_mpq_trainer_checkpoint(
                stage_output_dir=str(stage),
                expected_round=0,
                expected_w_bits=[4, 4],
                explicit_checkpoint=None,
            )

            self.assertEqual(resolved, str(checkpoint.resolve()))

    def test_rejects_checkpoint_when_manifest_bits_differ(self):
        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp) / "mpq_round_1"
            checkpoint = stage / "checkpoint-500"
            self._write_complete_checkpoint(checkpoint)
            write_mpq_stage_manifest(
                stage_output_dir=str(stage),
                round_index=1,
                w_bits=[3, 4],
                a_bits=4,
                quantization_approach="erq",
            )

            with self.assertRaisesRegex(ValueError, "manifest does not match"):
                resolve_mpq_trainer_checkpoint(
                    stage_output_dir=str(stage),
                    expected_round=1,
                    expected_w_bits=[4, 4],
                    explicit_checkpoint=None,
                )

    def test_rejects_cross_stage_explicit_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            expected_stage = root / "mpq_round_1"
            wrong_checkpoint = root / "mpq_round_0" / "checkpoint-500"
            expected_stage.mkdir()
            self._write_complete_checkpoint(wrong_checkpoint)

            with self.assertRaisesRegex(ValueError, "different MPQ stage"):
                resolve_mpq_trainer_checkpoint(
                    stage_output_dir=str(expected_stage),
                    expected_round=1,
                    expected_w_bits=[3, 4],
                    explicit_checkpoint=str(wrong_checkpoint),
                )


class SpqMaterializationRoutingTest(unittest.TestCase):
    @staticmethod
    def _args(*, w_bits, a_bits):
        return SimpleNamespace(
            quantization_approach="erq",
            mpq=False,
            w_bits=w_bits,
            a_bits=a_bits,
        )

    def test_same_weight_bits_but_changed_activation_bits_requantizes(self):
        model = _DummyHighwayModel()
        manager = _DummyQuantizationManager(model)
        source_args = self._args(w_bits=4, a_bits=8)
        source = QuantCheckpointSource(
            state_dict=model.state_dict(),
            quant_args=source_args,
            w_bits=4,
            a_bits=8,
            path="w4a8.safetensors",
        )

        materialize_spq_stage(
            base_fp_model=_DummyHighwayModel(),
            quantization_manager=manager,
            stage_quant_args=self._args(w_bits=4, a_bits=4),
            stage_output_dir="unused",
            source=source,
        )

        self.assertEqual(manager.requantize_calls, 1)
        self.assertEqual(manager.load_calls, 0)

    def test_identical_weight_and_activation_layout_loads_directly(self):
        model = _DummyHighwayModel()
        manager = _DummyQuantizationManager(model)
        source_args = self._args(w_bits=4, a_bits=4)
        source = QuantCheckpointSource(
            state_dict=model.state_dict(),
            quant_args=source_args,
            w_bits=4,
            a_bits=4,
            path="w4a4.safetensors",
        )

        materialize_spq_stage(
            base_fp_model=_DummyHighwayModel(),
            quantization_manager=manager,
            stage_quant_args=self._args(w_bits=4, a_bits=4),
            stage_output_dir="unused",
            source=source,
        )

        self.assertEqual(manager.load_calls, 1)
        self.assertEqual(manager.requantize_calls, 0)


class ThresholdPolicyPersistenceTest(unittest.TestCase):
    def test_stage_policy_and_final_manifest_embed_thresholds(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stage = root / "mpq_round_2"
            stage.mkdir()
            model = SimpleNamespace(config=SimpleNamespace(threshold=0.8))
            thresholds = [0.55, 0.4, 0.2, 0.1]
            bits = [3, 3, 5, 5]

            policy = _persist_threshold_policy(
                model=model,
                stage_output_dir=stage,
                thresholds=thresholds,
                bitwidth=bits,
                calibration_metrics={"acc": 0.86},
                validation_metrics={"eval_accuracy": 0.85},
                real_exit_b1_metrics={"real_exit_b1_accuracy": 0.849},
            )

            self.assertEqual(model.config.threshold, thresholds)
            self.assertEqual(policy["thresholds"], thresholds)
            self.assertEqual(policy["average_weight_bits"], 4.0)
            self.assertEqual(
                json.loads((stage / "threshold_policy.json").read_text())["thresholds"],
                thresholds,
            )

            (stage / "model.safetensors").write_bytes(b"checkpoint")
            (stage / "config.json").write_text(
                json.dumps({"threshold": 0.8}),
                encoding="utf-8",
            )
            best = {
                "round": 2,
                "output_dir": str(stage),
                "thresholds": thresholds,
                "bitwidth": bits,
                "acc": 0.85,
                "bops": 123.0,
                "metrics": {"eval_accuracy": 0.85},
                "real_exit_b1_metrics": {"real_exit_b1_accuracy": 0.849},
            }

            manifest = _finalize_deployment_selection(
                base_output_dir=root,
                best=best,
                target_acc=0.85,
            )

            self.assertEqual(
                json.loads((stage / "config.json").read_text())["threshold"],
                thresholds,
            )
            self.assertEqual(manifest["thresholds"], thresholds)
            self.assertEqual(manifest["average_weight_bits"], 4.0)
            self.assertTrue((root / "deployment_manifest.json").is_file())


class FixedAblationEvaluationTest(unittest.TestCase):
    def test_evaluates_fixed_thresholds_without_a_sweep(self):
        class FakeTrainer:
            def __init__(self):
                self.model = SimpleNamespace(
                    total_layers=2,
                    position_exits={1: object()},
                    exit_threshold=None,
                    config=SimpleNamespace(threshold=None),
                )
                self.bops_config = object()
                self.saved_model = False

            def evaluate(self, *, eval_dataset):
                self.asserted_dataset = eval_dataset
                return {
                    "eval_accuracy": 0.75,
                    "eval_exit_at/layer_1": 3,
                    "eval_exit_at/layer_2": 1,
                }

            def log_metrics(self, *args, **kwargs):
                self.logged_metrics = args[1]

            def save_metrics(self, *args, **kwargs):
                pass

            def save_model(self, output_dir):
                self.saved_model = True

        trainer = FakeTrainer()
        with tempfile.TemporaryDirectory() as temp, patch(
            "maqee.workflows.search_mpq.compute_bops",
            return_value={
                "total_bops": 48.0,
                "avg_bops_per_sample": 12.0,
                "bops_per_exit_path": {1: 8.0, 2: 16.0},
            },
        ), patch(
            "maqee.workflows.search_mpq._evaluate_real_exit_batch1",
            return_value={"real_exit_b1_accuracy": 0.74},
        ):
            result = _evaluate_fixed_threshold_stage(
                trainer=trainer,
                eval_dataset="validation",
                stage_output_dir=temp,
                bitwidth=[5, 3],
                thresholds=0.8,
            )

            self.assertEqual(result["metrics"]["eval_avg_bops_per_sample"], 12.0)
            self.assertNotIn("eval_bops_per_exit_path", trainer.logged_metrics)
            self.assertEqual(result["thresholds"], [0.8])
            self.assertEqual(trainer.asserted_dataset, "validation")
            self.assertTrue(trainer.saved_model)
            payload = json.loads((Path(temp) / "fixed_ablation_results.json").read_text())
            self.assertEqual(payload["mode"], "fixed_no_threshold_search")


class MpqWarmStartTest(unittest.TestCase):
    def test_changed_module_keeps_trained_weights_but_recalibrates_weight_quantizer(self):
        class QuantLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(2, 2))
                self.bias = torch.nn.Parameter(torch.zeros(2))
                self.input_quantizer = UniformQuantizer(
                    n_bits=4,
                    channel_wise=False,
                    is_act=True,
                )
                self.weight_quantizer = UniformQuantizer(
                    n_bits=3,
                    channel_wise=True,
                    is_act=False,
                )

        model = torch.nn.Module()
        model.layer = QuantLayer()
        previous = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }
        previous["layer.weight"].fill_(7.0)
        previous["layer.bias"].fill_(3.0)
        previous["layer.input_quantizer.delta"].fill_(5.0)
        previous["layer.weight_quantizer.delta"].fill_(11.0)
        model.layer.weight_quantizer.delta.fill_(2.0)

        load_prev_checkpoint_excluding_changed(
            model=model,
            prev_state_dict=previous,
            changed_quant_modules={"layer"},
        )

        torch.testing.assert_close(model.layer.weight, torch.full_like(model.layer.weight, 7.0))
        torch.testing.assert_close(model.layer.bias, torch.full_like(model.layer.bias, 3.0))
        torch.testing.assert_close(
            model.layer.input_quantizer.delta,
            torch.full_like(model.layer.input_quantizer.delta, 5.0),
        )
        torch.testing.assert_close(
            model.layer.weight_quantizer.delta,
            torch.full_like(model.layer.weight_quantizer.delta, 2.0),
        )

    def test_changed_weight_quantizer_is_recalibrated_against_loaded_weight(self):
        class QuantLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.tensor([[-8.0, -4.0], [4.0, 8.0]])
                )
                self.weight_quantizer = UniformQuantizer(
                    n_bits=3,
                    channel_wise=True,
                    is_act=False,
                )
                self.weight_quantizer.calibrate(torch.full_like(self.weight, 0.25))

        model = torch.nn.Module()
        model.layer = QuantLayer()
        stale_delta = model.layer.weight_quantizer.delta.detach().clone()

        _recalibrate_changed_weight_quantizers(
            model=model,
            changed_modules={"layer"},
        )

        self.assertFalse(torch.equal(model.layer.weight_quantizer.delta, stale_delta))
        self.assertTrue(bool(model.layer.weight_quantizer.inited.all()))
