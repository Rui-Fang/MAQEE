from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn


_LAYER_RE = re.compile(r"(?:^|\.)encoder\.layer\.(\d+)(?:\.|$)")
_ARTIFACT_VERSION = 1


def map_route_a_bits(logical_bits: int) -> int:
    """Map an MPQ precision to a hardware-friendly Route-A container."""

    bits = int(logical_bits)
    if not 2 <= bits <= 8:
        raise ValueError(f"Route A supports logical precisions in [2, 8], got {bits}.")
    return 4 if bits <= 4 else 8


def _parse_int_list(values: str | Iterable[int]) -> list[int]:
    if isinstance(values, str):
        parsed = [part.strip() for part in values.split(",") if part.strip()]
        if not parsed:
            raise ValueError("Expected a non-empty comma-separated integer list.")
        return [int(part) for part in parsed]
    return [int(value) for value in values]


def _module_layer(name: str) -> int | None:
    match = _LAYER_RE.search(name)
    return int(match.group(1)) if match else None


def _input_qparam_source(module_name: str, checkpoint_keys: set[str]) -> str:
    """Match MAQEE's shared-QKV activation quantization inference semantics."""

    for projection in (".attention.attention.key", ".attention.attention.value"):
        if module_name.endswith(projection):
            query_name = module_name[: -len(projection)] + ".attention.attention.query"
            if f"{query_name}.input_quantizer.delta" in checkpoint_keys:
                return query_name
    return module_name


def _segment_plan(num_layers: int, exit_layers: list[int]) -> list[dict[str, Any]]:
    boundaries = sorted(set(int(layer) for layer in exit_layers))
    if any(layer <= 0 or layer >= num_layers for layer in boundaries):
        raise ValueError(
            f"Exit layers must be between 1 and {num_layers - 1}; got {boundaries}."
        )
    segments: list[dict[str, Any]] = []
    start = 1
    for index, end in enumerate([*boundaries, num_layers]):
        segments.append(
            {
                "id": index,
                "start_layer": start,
                "end_layer": end,
                "exit_after": end if end in boundaries else None,
                "kernel_graph": f"segment_{index}_bs{{batch_bucket}}",
            }
        )
        start = end + 1
    return segments


def _segment_for_layer(layer_index: int | None, segments: list[dict[str, Any]]) -> int | None:
    if layer_index is None:
        return None
    one_based = layer_index + 1
    for segment in segments:
        if segment["start_layer"] <= one_based <= segment["end_layer"]:
            return int(segment["id"])
    return None


def _tensor_clone(handle, key: str) -> torch.Tensor:
    return handle.get_tensor(key).detach().cpu().contiguous().clone()


def _quantize_codes(
    weight: torch.Tensor,
    *,
    bits: int,
    delta: torch.Tensor,
    zero_point: torch.Tensor,
    inv_delta: torch.Tensor | None = None,
    delta_2: torch.Tensor | None = None,
    zero_point_2: torch.Tensor | None = None,
    inv_delta_2: torch.Tensor | None = None,
    top_indices: torch.Tensor | None = None,
    nottop_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    levels = 2**int(bits)

    def quantize(
        value: torch.Tensor,
        scale: torch.Tensor,
        zp: torch.Tensor,
        inv_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        inverse = torch.reciprocal(scale) if inv_scale is None else inv_scale
        code = torch.round(value * inverse) + zp
        return code.clamp_(0, levels - 1).to(torch.uint8)

    if delta_2 is None:
        return quantize(weight, delta, zero_point, inv_delta)

    if top_indices is None or nottop_indices is None or zero_point_2 is None:
        raise ValueError("Two-part quantization is missing its second qparams or column indices.")
    if weight.ndim != 2:
        raise ValueError(f"Two-part Route-A export currently requires 2D weights, got {weight.shape}.")

    codes = torch.empty_like(weight, dtype=torch.uint8)
    top = top_indices.long()
    nottop = nottop_indices.long()
    codes[:, top] = quantize(weight[:, top], delta, zero_point, inv_delta)
    codes[:, nottop] = quantize(
        weight[:, nottop], delta_2, zero_point_2, inv_delta_2
    )
    return codes


def pack_uint4(codes: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack unsigned 4-bit codes, low nibble first."""

    flat = codes.contiguous().view(-1)
    if flat.numel() and int(flat.max()) > 15:
        raise ValueError("Cannot pack a code larger than 15 into a 4-bit container.")
    original_numel = int(flat.numel())
    if original_numel % 2:
        flat = torch.cat((flat, torch.zeros(1, dtype=torch.uint8)))
    packed = flat[0::2] | (flat[1::2] << 4)
    return packed.contiguous(), original_numel


def unpack_uint4(packed: torch.Tensor, numel: int) -> torch.Tensor:
    flat = packed.contiguous().view(-1).to(torch.uint8)
    values = torch.empty(flat.numel() * 2, dtype=torch.uint8, device=flat.device)
    values[0::2] = flat & 0x0F
    values[1::2] = flat >> 4
    return values[: int(numel)]


def _dequantize_codes(
    codes: torch.Tensor,
    *,
    delta: torch.Tensor,
    zero_point: torch.Tensor,
    delta_2: torch.Tensor | None = None,
    zero_point_2: torch.Tensor | None = None,
    top_indices: torch.Tensor | None = None,
    nottop_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    if delta_2 is None:
        return (codes.to(delta.dtype) - zero_point) * delta

    if top_indices is None or nottop_indices is None or zero_point_2 is None:
        raise ValueError("Two-part dequantization is missing qparams.")
    output = torch.empty(codes.shape, dtype=delta.dtype, device=codes.device)
    top = top_indices.long()
    nottop = nottop_indices.long()
    output[:, top] = (codes[:, top].to(delta.dtype) - zero_point) * delta
    output[:, nottop] = (codes[:, nottop].to(delta_2.dtype) - zero_point_2) * delta_2
    return output


def export_route_a_artifact(
    checkpoint: str | Path,
    output_dir: str | Path,
    *,
    logical_bits: str | Iterable[int],
    exit_layers: str | Iterable[int] = (),
    activation_bits: int = 4,
    default_weight_bits: int = 4,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export an ERQ MPQ checkpoint into a Route-A packed-weight sidecar.

    Logical W2/W3/W4 values are stored in INT4 containers, while W5-W8 values
    are stored in INT8 containers. The original logical quantization grids are
    preserved exactly; this is a storage/execution mapping, not requantization.
    """

    checkpoint_path = Path(checkpoint)
    output_path = Path(output_dir)
    weights_path = output_path / "route_a_weights.safetensors"
    manifest_path = output_path / "route_a_manifest.json"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    if int(activation_bits) != 4:
        raise ValueError(f"Route A currently requires fixed A4, got A{activation_bits}.")
    bits_by_layer = _parse_int_list(logical_bits)
    exits = _parse_int_list(exit_layers) if exit_layers else []
    segments = _segment_plan(len(bits_by_layer), exits)

    if output_path.exists() and any(output_path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_path}. Pass overwrite=True to replace Route-A files."
        )
    output_path.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    modules: list[dict[str, Any]] = []
    logical_bytes = 0
    packed_bytes = 0

    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as handle:
        checkpoint_keys = set(handle.keys())
        weight_keys = sorted(
            key
            for key in checkpoint_keys
            if key.endswith(".weight")
            and f"{key[:-7]}.weight_quantizer.delta" in checkpoint_keys
        )
        if not weight_keys:
            raise ValueError(f"No ERQ quantized weights found in {checkpoint_path}.")

        for module_index, weight_key in enumerate(weight_keys):
            module_name = weight_key[:-7]
            layer = _module_layer(module_name)
            source_bits = bits_by_layer[layer] if layer is not None else int(default_weight_bits)
            container_bits = map_route_a_bits(source_bits)
            prefix = f"m{module_index}"

            weight = _tensor_clone(handle, weight_key)
            qprefix = f"{module_name}.weight_quantizer"
            delta = _tensor_clone(handle, f"{qprefix}.delta")
            zero_point = _tensor_clone(handle, f"{qprefix}.zero_point")
            inv_delta_key = f"{qprefix}.inv_delta"
            inv_delta = (
                _tensor_clone(handle, inv_delta_key)
                if inv_delta_key in checkpoint_keys
                else torch.reciprocal(delta)
            )
            delta_2_key = f"{qprefix}.delta_2"
            two_part = delta_2_key in checkpoint_keys
            delta_2 = _tensor_clone(handle, delta_2_key) if two_part else None
            zero_point_2 = (
                _tensor_clone(handle, f"{qprefix}.zero_point_2") if two_part else None
            )
            inv_delta_2_key = f"{qprefix}.inv_delta_2"
            inv_delta_2 = (
                (
                    _tensor_clone(handle, inv_delta_2_key)
                    if inv_delta_2_key in checkpoint_keys
                    else torch.reciprocal(delta_2)
                )
                if two_part
                else None
            )
            top_indices = (
                _tensor_clone(handle, f"{qprefix}.unique_top_indices") if two_part else None
            )
            nottop_indices = (
                _tensor_clone(handle, f"{qprefix}.unique_nottop_indices") if two_part else None
            )

            codes = _quantize_codes(
                weight,
                bits=source_bits,
                delta=delta,
                zero_point=zero_point,
                inv_delta=inv_delta,
                delta_2=delta_2,
                zero_point_2=zero_point_2,
                inv_delta_2=inv_delta_2,
                top_indices=top_indices,
                nottop_indices=nottop_indices,
            )
            if container_bits == 4:
                packed, code_numel = pack_uint4(codes)
            else:
                packed, code_numel = codes.contiguous().view(-1), int(codes.numel())

            tensors[f"{prefix}.packed_weight"] = packed
            tensors[f"{prefix}.weight_delta"] = delta
            tensors[f"{prefix}.weight_zero_point"] = zero_point
            tensors[f"{prefix}.weight_inv_delta"] = inv_delta
            if two_part:
                tensors[f"{prefix}.weight_delta_2"] = delta_2
                tensors[f"{prefix}.weight_zero_point_2"] = zero_point_2
                tensors[f"{prefix}.weight_inv_delta_2"] = inv_delta_2
                tensors[f"{prefix}.top_indices"] = top_indices
                tensors[f"{prefix}.nottop_indices"] = nottop_indices

            bias_key = f"{module_name}.bias"
            if bias_key in checkpoint_keys:
                tensors[f"{prefix}.bias"] = _tensor_clone(handle, bias_key)

            input_source = _input_qparam_source(module_name, checkpoint_keys)
            input_qprefix = f"{input_source}.input_quantizer"
            input_delta_key = f"{input_qprefix}.delta"
            if input_delta_key in checkpoint_keys:
                tensors[f"{prefix}.input_delta"] = _tensor_clone(handle, input_delta_key)
                tensors[f"{prefix}.input_zero_point"] = _tensor_clone(
                    handle, f"{input_qprefix}.zero_point"
                )
                input_inv_delta_key = f"{input_qprefix}.inv_delta"
                tensors[f"{prefix}.input_inv_delta"] = (
                    _tensor_clone(handle, input_inv_delta_key)
                    if input_inv_delta_key in checkpoint_keys
                    else torch.reciprocal(tensors[f"{prefix}.input_delta"])
                )

            unpacked = (
                unpack_uint4(packed, code_numel).reshape(codes.shape)
                if container_bits == 4
                else packed.reshape(codes.shape)
            )
            max_abs_error = float((unpacked.to(torch.int16) - codes.to(torch.int16)).abs().max().item())

            logical_bytes += (int(weight.numel()) * int(source_bits) + 7) // 8
            packed_bytes += int(packed.numel())
            modules.append(
                {
                    "name": module_name,
                    "tensor_prefix": prefix,
                    "kind": "linear" if weight.ndim == 2 else "conv",
                    "shape": list(weight.shape),
                    "logical_weight_bits": int(source_bits),
                    "container_weight_bits": int(container_bits),
                    "activation_bits": 4,
                    "code_numel": code_numel,
                    "two_part": bool(two_part),
                    "layer_index": layer,
                    "segment_id": _segment_for_layer(layer, segments),
                    "kernel": f"w{container_bits}a4",
                    "input_qparams_source": input_source,
                    "export_max_abs_error": max_abs_error,
                }
            )

    save_file(tensors, str(weights_path))
    manifest: dict[str, Any] = {
        "format": "maqee-route-a",
        "version": _ARTIFACT_VERSION,
        "source_checkpoint": str(checkpoint_path.resolve()),
        "activation_bits": 4,
        "logical_bits_by_layer": bits_by_layer,
        "container_bits_by_layer": [map_route_a_bits(bit) for bit in bits_by_layer],
        "default_weight_bits": int(default_weight_bits),
        "exit_layers": exits,
        "segments": segments,
        "modules": modules,
        "storage": {
            "weights": weights_path.name,
            "packed_weight_bytes": packed_bytes,
            "logical_weight_bytes_ceil": logical_bytes,
        },
        "runtime": {
            "reference_backend": "torch-int8",
            "preferred_backend": "triton-route-a-hybrid-all-linears",
            "kernels": [
                "packed-w4a4-linear",
                "packed-w8a4-linear",
                "packed-two-part-linear",
                "packed-two-part-qkv",
            ],
            "segment_runtime": "cuda-graph",
            "batch_buckets": [1, 4, 8, 16],
            "true_early_exit": True,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


@dataclass(frozen=True)
class RouteAModuleSpec:
    name: str
    tensor_prefix: str
    shape: tuple[int, ...]
    logical_weight_bits: int
    container_weight_bits: int
    two_part: bool
    kernel: str


class RouteAArtifact:
    """Reader for a Route-A packed-weight sidecar."""

    def __init__(self, path: str | Path):
        artifact_path = Path(path)
        manifest_path = (
            artifact_path / "route_a_manifest.json" if artifact_path.is_dir() else artifact_path
        )
        self.root = manifest_path.parent
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("format") != "maqee-route-a":
            raise ValueError(f"Not a MAQEE Route-A artifact: {manifest_path}")
        if int(self.manifest.get("version", -1)) != _ARTIFACT_VERSION:
            raise ValueError(
                f"Unsupported Route-A artifact version {self.manifest.get('version')}."
            )
        self.weights_path = self.root / self.manifest["storage"]["weights"]
        self._tensors: dict[str, torch.Tensor] | None = None
        self._modules = {entry["name"]: entry for entry in self.manifest["modules"]}

    @property
    def module_names(self) -> tuple[str, ...]:
        return tuple(self._modules)

    def spec(self, module_name: str) -> RouteAModuleSpec:
        entry = self._modules[module_name]
        return RouteAModuleSpec(
            name=entry["name"],
            tensor_prefix=entry["tensor_prefix"],
            shape=tuple(entry["shape"]),
            logical_weight_bits=int(entry["logical_weight_bits"]),
            container_weight_bits=int(entry["container_weight_bits"]),
            two_part=bool(entry["two_part"]),
            kernel=entry["kernel"],
        )

    def tensors(self) -> dict[str, torch.Tensor]:
        if self._tensors is None:
            self._tensors = load_file(str(self.weights_path), device="cpu")
        return self._tensors

    def module_tensors(self, module_name: str) -> dict[str, torch.Tensor]:
        prefix = self.spec(module_name).tensor_prefix + "."
        return {
            key.removeprefix(prefix): value
            for key, value in self.tensors().items()
            if key.startswith(prefix)
        }

    def unpack_codes(self, module_name: str) -> torch.Tensor:
        spec = self.spec(module_name)
        tensors = self.module_tensors(module_name)
        packed = tensors["packed_weight"]
        numel = 1
        for dimension in spec.shape:
            numel *= dimension
        if spec.container_weight_bits == 4:
            codes = unpack_uint4(packed, numel)
        else:
            codes = packed[:numel]
        return codes.reshape(spec.shape)

    def dequantized_weight(self, module_name: str) -> torch.Tensor:
        spec = self.spec(module_name)
        tensors = self.module_tensors(module_name)
        return _dequantize_codes(
            self.unpack_codes(module_name),
            delta=tensors["weight_delta"],
            zero_point=tensors["weight_zero_point"],
            delta_2=tensors.get("weight_delta_2"),
            zero_point_2=tensors.get("weight_zero_point_2"),
            top_indices=tensors.get("top_indices"),
            nottop_indices=tensors.get("nottop_indices"),
        ).reshape(spec.shape)


class RouteALinear(nn.Module):
    """Executable Route-A linear layer using PyTorch's INT8 GEMM backend.

    W3/W4 and A4 values are represented exactly as centered INT8 operands for
    ``torch._int_mm``. W5/W6 also fit this path. The artifact remains packed;
    weights are expanded once when the runtime is prepared.
    """

    def __init__(self, artifact: RouteAArtifact, module_name: str, device: torch.device):
        super().__init__()
        spec = artifact.spec(module_name)
        if len(spec.shape) != 2:
            raise ValueError(f"RouteALinear requires a matrix weight, got {spec.shape}.")
        tensors = artifact.module_tensors(module_name)
        codes = artifact.unpack_codes(module_name)

        self.module_name = module_name
        self.in_features = int(spec.shape[1])
        self.out_features = int(spec.shape[0])
        self.logical_weight_bits = spec.logical_weight_bits
        self.container_weight_bits = spec.container_weight_bits
        self.two_part = spec.two_part

        input_delta = tensors.get("input_delta")
        input_zero_point = tensors.get("input_zero_point")
        if input_delta is None or input_zero_point is None:
            raise ValueError(f"{module_name} has no calibrated activation qparams.")
        if input_delta.numel() != 1 or input_zero_point.numel() != 1:
            raise ValueError(
                f"{module_name} requires scalar A4 qparams for the INT8 backend; "
                f"got delta={tuple(input_delta.shape)}, zero_point={tuple(input_zero_point.shape)}."
            )

        self.register_buffer("input_delta", input_delta.float().to(device), persistent=False)
        input_inv_delta = tensors.get("input_inv_delta", torch.reciprocal(input_delta))
        self.register_buffer(
            "input_inv_delta", input_inv_delta.float().to(device), persistent=False
        )
        self.register_buffer(
            "input_zero_point", input_zero_point.float().to(device), persistent=False
        )
        self.register_buffer(
            "bias",
            tensors.get("bias", torch.zeros(self.out_features)).float().to(device),
            persistent=False,
        )

        top = tensors.get("top_indices")
        nottop = tensors.get("nottop_indices")
        if self.two_part:
            if top is None or nottop is None:
                raise ValueError(f"{module_name} is missing two-part column indices.")
            self.register_buffer("top_indices", top.long().to(device), persistent=False)
            self.register_buffer("nottop_indices", nottop.long().to(device), persistent=False)
            self._register_weight_part(
                "top",
                codes[:, top.long()],
                tensors["weight_zero_point"],
                tensors["weight_delta"],
                device,
            )
            self._register_weight_part(
                "nottop",
                codes[:, nottop.long()],
                tensors["weight_zero_point_2"],
                tensors["weight_delta_2"],
                device,
            )
        else:
            self._register_weight_part(
                "all",
                codes,
                tensors["weight_zero_point"],
                tensors["weight_delta"],
                device,
            )

    def _register_weight_part(
        self,
        name: str,
        codes: torch.Tensor,
        zero_point: torch.Tensor,
        delta: torch.Tensor,
        device: torch.device,
    ) -> None:
        centered = codes.to(torch.int16) - zero_point.to(torch.int16)
        if centered.numel() and (
            int(centered.min()) < -128 or int(centered.max()) > 127
        ):
            raise ValueError(
                f"{self.module_name} W{self.logical_weight_bits} centered values do not fit INT8."
            )
        self.register_buffer(
            f"weight_{name}",
            centered.to(torch.int8).contiguous().to(device),
            persistent=False,
        )
        int8_weight = centered.to(torch.int8).contiguous()
        # Pad narrow ERQ outlier partitions to a tile supported by cuBLASLt.
        padded_k = max(128, ((int(int8_weight.shape[1]) + 7) // 8) * 8)
        if padded_k != int8_weight.shape[1]:
            int8_weight = F.pad(int8_weight, (0, padded_k - int8_weight.shape[1]))
        padded_n = ((int(int8_weight.shape[0]) + 7) // 8) * 8
        if padded_n != int8_weight.shape[0]:
            int8_weight = F.pad(int8_weight, (0, 0, 0, padded_n - int8_weight.shape[0]))
        self.register_buffer(
            f"weight_{name}_int_mm",
            int8_weight.t().contiguous().to(device),
            persistent=False,
        )
        self.register_buffer(
            f"weight_delta_{name}",
            delta.float().reshape(-1).to(device),
            persistent=False,
        )

    def _quantize_input(self, x: torch.Tensor) -> torch.Tensor:
        code = torch.round(x.float() * self.input_inv_delta) + self.input_zero_point
        code = code.clamp_(0, 15)
        centered = code - self.input_zero_point
        return centered.to(torch.int8)

    @staticmethod
    def _int_mm(
        x: torch.Tensor, weight_t: torch.Tensor, output_features: int
    ) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        original_rows = int(flat.shape[0])
        if flat.device.type == "cuda" and original_rows <= 16:
            # torch._int_mm/cuBLASLt does not dispatch an INT8 kernel for tiny
            # M. Exit classifiers are M=1 at batch=1, so pad once and slice.
            flat = F.pad(flat, (0, 0, 0, 17 - original_rows))
        if flat.shape[1] < weight_t.shape[0]:
            flat = F.pad(flat, (0, weight_t.shape[0] - flat.shape[1]))
        if flat.device.type == "cuda":
            return torch._int_mm(flat, weight_t)[:original_rows, :output_features]
        return (flat.to(torch.int32) @ weight_t.to(torch.int32))[
            :original_rows, :output_features
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_shape = (*x.shape[:-1], self.out_features)
        qinput = self._quantize_input(x)
        if self.two_part:
            top_acc = self._int_mm(
                qinput.index_select(-1, self.top_indices),
                self.weight_top_int_mm,
                self.out_features,
            )
            nottop_acc = self._int_mm(
                qinput.index_select(-1, self.nottop_indices),
                self.weight_nottop_int_mm,
                self.out_features,
            )
            output = (
                top_acc.float() * self.weight_delta_top
                + nottop_acc.float() * self.weight_delta_nottop
            ) * self.input_delta
        else:
            output = (
                self._int_mm(qinput, self.weight_all_int_mm, self.out_features).float()
                * self.weight_delta_all
                * self.input_delta
            )
        return (output + self.bias).reshape(output_shape).to(dtype=x.dtype)

    def reference(self, x: torch.Tensor) -> torch.Tensor:
        """Floating-point reference with the exact Route-A quantization grid."""

        qinput = self._quantize_input(x).float() * self.input_delta
        if self.two_part:
            weight_top = self.weight_top.float() * self.weight_delta_top[:, None]
            weight_nottop = self.weight_nottop.float() * self.weight_delta_nottop[:, None]
            output = F.linear(qinput.index_select(-1, self.top_indices), weight_top)
            output = output + F.linear(
                qinput.index_select(-1, self.nottop_indices), weight_nottop
            )
            return (output + self.bias).to(dtype=x.dtype)
        weight = self.weight_all.float() * self.weight_delta_all[:, None]
        return F.linear(qinput, weight, self.bias).to(dtype=x.dtype)


def prepare_route_a_model(
    model: nn.Module,
    artifact: str | Path | RouteAArtifact,
    *,
    device: str | torch.device = "cuda",
    strict: bool = True,
    policy: str = "hybrid-all-linears",
) -> dict[str, Any]:
    """Replace compatible ERQ linear layers with Route-A integer kernels.

    ``hybrid-all-linears`` installs tuned packed Triton kernels for encoder
    QKV, two-part intermediate projections, attention/MLP output projections,
    and compatible exit classifiers. ``all`` is the generic torch INT8
    correctness backend; ``none`` retains the original ERQ fast path.
    """

    route_artifact = artifact if isinstance(artifact, RouteAArtifact) else RouteAArtifact(artifact)
    target_device = torch.device(device)
    normalized_policy = str(policy).lower()
    hybrid_policies = {
        "qkv",
        "qkv-w4",
        "mlp",
        "mlp-w4",
        "outputs",
        "outputs-w4",
        "all-linears",
        "hybrid",
        "hybrid-w4",
        "hybrid-outputs",
        "hybrid-all-linears",
    }
    if normalized_policy not in {"none", "all", *hybrid_policies}:
        raise ValueError(
            f"Unknown Route-A runtime policy {policy!r}; expected 'none', 'all', "
            f"or one of {sorted(hybrid_policies)}."
        )
    replaced: list[str] = []
    skipped: dict[str, str] = {}
    fused_qkv: list[str] = []

    install_qkv = normalized_policy in {
        "qkv",
        "qkv-w4",
        "hybrid",
        "hybrid-w4",
        "hybrid-outputs",
        "hybrid-all-linears",
    }
    install_mlp = normalized_policy in {
        "mlp",
        "mlp-w4",
        "outputs",
        "outputs-w4",
        "hybrid",
        "hybrid-w4",
        "hybrid-outputs",
        "all-linears",
        "hybrid-all-linears",
    }
    install_attention_output = normalized_policy in {
        "outputs",
        "outputs-w4",
        "hybrid-outputs",
        "all-linears",
        "hybrid-all-linears",
    }
    install_two_part_linear = normalized_policy in {
        "all-linears",
        "hybrid-all-linears",
    }
    install_auxiliary_linears = normalized_policy == "hybrid-all-linears"
    w4_only = normalized_policy.endswith("-w4")

    if install_qkv:
        from .triton_backend import RouteATritonQKV

        for layer_index in range(len(route_artifact.manifest["logical_bits_by_layer"])):
            attention_name = f"vit.encoder.layer.{layer_index}.attention.attention"
            qkv_names = tuple(
                f"{attention_name}.{projection}"
                for projection in ("query", "key", "value")
            )
            if not all(name in route_artifact.module_names for name in qkv_names):
                continue
            if w4_only and any(
                route_artifact.spec(name).container_weight_bits != 4
                for name in qkv_names
            ):
                continue
            try:
                attention = model.get_submodule(attention_name)
                attention._route_a_qkv = RouteATritonQKV(
                    route_artifact, qkv_names, target_device
                )
                # Fused QKV replaces the individual projections and their FP32 caches.
                attention.query = nn.Identity()
                attention.key = nn.Identity()
                attention.value = nn.Identity()
                for cache_name in (
                    "_cached_qkv_weight",
                    "_cached_qkv_bias",
                    "_cached_qkv_splits",
                ):
                    if hasattr(attention, cache_name):
                        delattr(attention, cache_name)
                fused_qkv.append(attention_name)
            except (AttributeError, KeyError, ValueError) as exc:
                skipped[attention_name] = f"fused QKV unavailable: {exc}"

    for module_name in route_artifact.module_names:
        spec = route_artifact.spec(module_name)
        if len(spec.shape) != 2:
            skipped[module_name] = "non-linear weight"
            continue
        if normalized_policy == "none":
            skipped[module_name] = "baseline policy retained existing fused backend"
            continue
        entry = route_artifact._modules[module_name]
        if normalized_policy in hybrid_policies:
            is_encoder = entry.get("layer_index") is not None
            # Packing overhead favors wide, single-part MLP output projections.
            is_accelerated_output = (
                install_mlp
                and is_encoder
                and module_name.endswith(".output.dense")
                and (
                    install_attention_output
                    or ".attention.output.dense" not in module_name
                )
                and not spec.two_part
                and (not w4_only or spec.container_weight_bits == 4)
            )
            is_accelerated_intermediate = (
                install_two_part_linear
                and is_encoder
                and module_name.endswith(".intermediate.dense")
                and spec.two_part
            )
            is_accelerated_auxiliary = (
                install_auxiliary_linears
                and not spec.two_part
                and (
                    module_name == "classifier"
                    or (
                        module_name.startswith("vit.encoder.highway.")
                        and (
                            module_name.endswith(".cls_classifier")
                            or module_name.endswith(".core.qkv")
                            or module_name.endswith(".core.proj")
                        )
                    )
                )
            )
            if not (
                is_accelerated_output
                or is_accelerated_intermediate
                or is_accelerated_auxiliary
            ):
                skipped[module_name] = "hybrid policy retained existing fused backend"
                continue
        try:
            parent_name, _, child_name = module_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            current = getattr(parent, child_name)
            if not isinstance(current, nn.Linear):
                skipped[module_name] = f"model module is {type(current).__name__}, not Linear"
                continue
            if normalized_policy in hybrid_policies:
                from .triton_backend import (
                    RouteATritonLinear,
                    RouteATritonTwoPartLinear,
                )

                replacement_class = (
                    RouteATritonTwoPartLinear if spec.two_part else RouteATritonLinear
                )
                replacement = replacement_class(route_artifact, module_name, target_device)
            else:
                replacement = RouteALinear(route_artifact, module_name, target_device)
            setattr(parent, child_name, replacement)
            replaced.append(module_name)
        except (AttributeError, KeyError, ValueError) as exc:
            skipped[module_name] = str(exc)

    if strict and not replaced and not fused_qkv and normalized_policy != "none":
        raise RuntimeError(f"No Route-A linear modules were installed. Skips: {skipped}")
    model.eval().to(target_device)
    if hasattr(model, "_posthoc_eval_enabled"):
        model._posthoc_eval_enabled = False
    return {
        "replaced": replaced,
        "skipped": skipped,
        "fused_qkv": fused_qkv,
        "policy": normalized_policy,
        "true_early_exit_enabled": hasattr(model, "_posthoc_eval_enabled"),
    }


def benchmark_route_a_linear(
    artifact: str | Path,
    module_name: str,
    *,
    batch_size: int = 1,
    tokens: int = 197,
    warmup: int = 20,
    iterations: int = 100,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float16,
) -> dict[str, Any]:
    target_device = torch.device(device)
    layer = RouteALinear(RouteAArtifact(artifact), module_name, target_device)
    x = torch.randn(
        int(batch_size), int(tokens), layer.in_features, device=target_device, dtype=dtype
    )

    with torch.inference_mode():
        reference = layer.reference(x)
        actual = layer(x)
        max_abs_error = float((reference.float() - actual.float()).abs().max().item())
        mean_abs_error = float((reference.float() - actual.float()).abs().mean().item())

        for _ in range(int(warmup)):
            layer(x)
            layer.reference(x)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)

        def measure(fn) -> float:
            if target_device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(int(iterations)):
                    fn()
                end.record()
                end.synchronize()
                return float(start.elapsed_time(end) / int(iterations))
            start_time = time.perf_counter()
            for _ in range(int(iterations)):
                fn()
            return float((time.perf_counter() - start_time) * 1000 / int(iterations))

        route_ms = measure(lambda: layer(x))
        reference_ms = measure(lambda: layer.reference(x))

    return {
        "module": module_name,
        "shape": [batch_size, tokens, layer.in_features, layer.out_features],
        "logical_weight_bits": layer.logical_weight_bits,
        "container_weight_bits": layer.container_weight_bits,
        "route_a_ms": route_ms,
        "float_reference_ms": reference_ms,
        "speedup_vs_float_reference": reference_ms / route_ms if route_ms else None,
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "device": str(target_device),
    }
