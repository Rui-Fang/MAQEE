import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from maqee.deploy.route_a import (
    RouteAArtifact,
    RouteALinear,
    export_route_a_artifact,
    map_route_a_bits,
    pack_uint4,
    unpack_uint4,
)
from maqee.deploy.triton_backend import RouteATritonTwoPartLinear


class RouteADeployTest(unittest.TestCase):
    def test_bit_mapping(self):
        self.assertEqual(map_route_a_bits(3), 4)
        self.assertEqual(map_route_a_bits(4), 4)
        self.assertEqual(map_route_a_bits(5), 8)
        self.assertEqual(map_route_a_bits(6), 8)

    def test_uint4_round_trip_with_odd_length(self):
        values = torch.tensor([0, 1, 7, 15, 3], dtype=torch.uint8)
        packed, numel = pack_uint4(values)
        torch.testing.assert_close(unpack_uint4(packed, numel), values)

    def test_export_and_integer_linear_match_reference(self):
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model.safetensors"
            output = root / "artifact"
            name = "vit.encoder.layer.0.intermediate.dense"
            weight = torch.randn(6, 8)
            delta = torch.full((6, 1), 0.125)
            zero_point = torch.full((6, 1), 3.0)
            state = {
                f"{name}.weight": weight,
                f"{name}.bias": torch.randn(6),
                f"{name}.weight_quantizer.delta": delta,
                f"{name}.weight_quantizer.zero_point": zero_point,
                f"{name}.input_quantizer.delta": torch.tensor(0.25),
                f"{name}.input_quantizer.zero_point": torch.tensor(7.0),
            }
            save_file(state, str(checkpoint))
            manifest = export_route_a_artifact(
                checkpoint,
                output,
                logical_bits=[3],
                exit_layers=[],
            )

            self.assertEqual(manifest["container_bits_by_layer"], [4])
            self.assertEqual(manifest["modules"][0]["export_max_abs_error"], 0.0)
            self.assertTrue((output / "route_a_weights.safetensors").is_file())
            self.assertEqual(
                json.loads((output / "route_a_manifest.json").read_text())["format"],
                "maqee-route-a",
            )

            artifact = RouteAArtifact(output)
            layer = RouteALinear(artifact, name, torch.device("cpu"))
            x = torch.randn(2, 3, 8)
            torch.testing.assert_close(layer(x), layer.reference(x), rtol=1e-5, atol=1e-5)

    def test_two_part_w5_export(self):
        torch.manual_seed(11)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model.safetensors"
            name = "vit.encoder.layer.0.attention.attention.query"
            state = {
                f"{name}.weight": torch.randn(4, 6),
                f"{name}.bias": torch.randn(4),
                f"{name}.weight_quantizer.delta": torch.full((4, 1), 0.1),
                f"{name}.weight_quantizer.zero_point": torch.full((4, 1), 15.0),
                f"{name}.weight_quantizer.delta_2": torch.full((4, 1), 0.2),
                f"{name}.weight_quantizer.zero_point_2": torch.full((4, 1), 15.0),
                f"{name}.weight_quantizer.unique_top_indices": torch.tensor([1, 4]),
                f"{name}.weight_quantizer.unique_nottop_indices": torch.tensor([0, 2, 3, 5]),
                f"{name}.input_quantizer.delta": torch.tensor(0.2),
                f"{name}.input_quantizer.zero_point": torch.tensor(7.0),
            }
            save_file(state, str(checkpoint))
            manifest = export_route_a_artifact(
                checkpoint,
                root / "artifact",
                logical_bits=[5],
            )
            self.assertEqual(manifest["modules"][0]["container_weight_bits"], 8)

            artifact = RouteAArtifact(root / "artifact")
            layer = RouteALinear(artifact, name, torch.device("cpu"))
            x = torch.randn(2, 6)
            torch.testing.assert_close(layer(x), layer.reference(x), rtol=1e-5, atol=1e-5)
            if torch.cuda.is_available():
                triton_layer = RouteATritonTwoPartLinear(
                    artifact, name, torch.device("cuda")
                )
                cuda_x = x.cuda()
                torch.testing.assert_close(
                    triton_layer(cuda_x).cpu(),
                    layer.reference(x),
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_key_projection_uses_query_activation_qparams(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model.safetensors"
            query = "vit.encoder.layer.0.attention.attention.query"
            key = "vit.encoder.layer.0.attention.attention.key"
            state = {
                f"{key}.weight": torch.randn(4, 8),
                f"{key}.weight_quantizer.delta": torch.full((4, 1), 0.1),
                f"{key}.weight_quantizer.inv_delta": torch.full((4, 1), 10.0),
                f"{key}.weight_quantizer.zero_point": torch.full((4, 1), 3.0),
                f"{key}.input_quantizer.delta": torch.tensor(1.0),
                f"{key}.input_quantizer.inv_delta": torch.tensor(1.0),
                f"{key}.input_quantizer.zero_point": torch.tensor(0.0),
                f"{query}.input_quantizer.delta": torch.tensor(0.25),
                f"{query}.input_quantizer.inv_delta": torch.tensor(3.996),
                f"{query}.input_quantizer.zero_point": torch.tensor(7.0),
            }
            save_file(state, str(checkpoint))
            manifest = export_route_a_artifact(
                checkpoint,
                root / "artifact",
                logical_bits=[3],
            )
            module = manifest["modules"][0]
            self.assertEqual(module["input_qparams_source"], query)
            tensors = RouteAArtifact(root / "artifact").module_tensors(key)
            torch.testing.assert_close(tensors["input_delta"], torch.tensor(0.25))
            torch.testing.assert_close(tensors["input_inv_delta"], torch.tensor(3.996))
            torch.testing.assert_close(tensors["input_zero_point"], torch.tensor(7.0))


if __name__ == "__main__":
    unittest.main()
