from __future__ import annotations

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised only in CPU-only installations
    triton = None
    tl = None

from .route_a import RouteAArtifact


if triton is not None:

    @triton.jit
    def _w4a4_linear_kernel(
        x_ptr,
        packed_weight_ptr,
        weight_delta_ptr,
        weight_zero_point_ptr,
        input_delta_ptr,
        input_inv_delta_ptr,
        input_zero_point_ptr,
        bias_ptr,
        output_ptr,
        rows: tl.constexpr,
        out_features: tl.constexpr,
        in_features: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

        input_inv_delta = tl.load(input_inv_delta_ptr)
        input_zero_point = tl.load(input_zero_point_ptr)
        bytes_per_row: tl.constexpr = in_features // 2

        for start_k in range(0, in_features, BLOCK_K):
            offsets_k = start_k + tl.arange(0, BLOCK_K)
            input_offsets = offsets_m[:, None] * in_features + offsets_k[None, :]
            inputs = tl.load(
                x_ptr + input_offsets,
                mask=(offsets_m[:, None] < rows) & (offsets_k[None, :] < in_features),
                other=0.0,
            ).to(tl.float32)
            input_codes = tl.extra.cuda.libdevice.rint(inputs * input_inv_delta)
            input_codes = tl.maximum(0.0, tl.minimum(15.0, input_codes + input_zero_point))
            centered_input = (input_codes - input_zero_point).to(tl.int8)

            packed_offsets = (
                offsets_n[None, :] * bytes_per_row + offsets_k[:, None] // 2
            )
            packed = tl.load(
                packed_weight_ptr + packed_offsets,
                mask=(offsets_n[None, :] < out_features)
                & (offsets_k[:, None] < in_features),
                other=0,
            ).to(tl.int32)
            shifts = (offsets_k[:, None] & 1) * 4
            weight_codes = (packed >> shifts) & 0x0F
            weight_zero_points = tl.load(
                weight_zero_point_ptr + offsets_n,
                mask=offsets_n < out_features,
                other=0.0,
            )
            centered_weight = (weight_codes - weight_zero_points[None, :]).to(tl.int8)
            accumulator += tl.dot(centered_input, centered_weight)

        input_delta = tl.load(input_delta_ptr)
        weight_delta = tl.load(
            weight_delta_ptr + offsets_n,
            mask=offsets_n < out_features,
            other=0.0,
        )
        bias = tl.load(bias_ptr + offsets_n, mask=offsets_n < out_features, other=0.0)
        output = accumulator.to(tl.float32) * input_delta * weight_delta[None, :] + bias[None, :]
        output_offsets = offsets_m[:, None] * out_features + offsets_n[None, :]
        tl.store(
            output_ptr + output_offsets,
            output,
            mask=(offsets_m[:, None] < rows) & (offsets_n[None, :] < out_features),
        )

    @triton.jit
    def _w8a4_linear_kernel(
        x_ptr,
        weight_ptr,
        weight_delta_ptr,
        weight_zero_point_ptr,
        input_delta_ptr,
        input_inv_delta_ptr,
        input_zero_point_ptr,
        bias_ptr,
        output_ptr,
        rows: tl.constexpr,
        out_features: tl.constexpr,
        in_features: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        input_inv_delta = tl.load(input_inv_delta_ptr)
        input_zero_point = tl.load(input_zero_point_ptr)
        for start_k in range(0, in_features, BLOCK_K):
            offsets_k = start_k + tl.arange(0, BLOCK_K)
            inputs = tl.load(
                x_ptr + offsets_m[:, None] * in_features + offsets_k[None, :],
                mask=(offsets_m[:, None] < rows) & (offsets_k[None, :] < in_features),
                other=0.0,
            ).to(tl.float32)
            input_codes = tl.extra.cuda.libdevice.rint(inputs * input_inv_delta)
            input_codes = tl.maximum(0.0, tl.minimum(15.0, input_codes + input_zero_point))
            centered_input = (input_codes - input_zero_point).to(tl.int8)
            codes = tl.load(
                weight_ptr + offsets_n[None, :] * in_features + offsets_k[:, None],
                mask=(offsets_n[None, :] < out_features)
                & (offsets_k[:, None] < in_features),
                other=0,
            ).to(tl.int32)
            zero_points = tl.load(
                weight_zero_point_ptr + offsets_n,
                mask=offsets_n < out_features,
                other=0.0,
            )
            accumulator += tl.dot(
                centered_input, (codes - zero_points[None, :]).to(tl.int8)
            )
        scale = tl.load(input_delta_ptr) * tl.load(
            weight_delta_ptr + offsets_n, mask=offsets_n < out_features, other=0.0
        )
        bias = tl.load(bias_ptr + offsets_n, mask=offsets_n < out_features, other=0.0)
        output = accumulator.to(tl.float32) * scale[None, :] + bias[None, :]
        tl.store(
            output_ptr + offsets_m[:, None] * out_features + offsets_n[None, :],
            output,
            mask=(offsets_m[:, None] < rows) & (offsets_n[None, :] < out_features),
        )

    @triton.jit
    def _two_part_linear_kernel(
        x_ptr,
        weight_ptr,
        delta_1_ptr,
        zero_1_ptr,
        delta_2_ptr,
        zero_2_ptr,
        top_mask_ptr,
        input_delta_ptr,
        input_inv_delta_ptr,
        input_zero_point_ptr,
        bias_ptr,
        output_ptr,
        rows: tl.constexpr,
        out_features: tl.constexpr,
        in_features: tl.constexpr,
        CONTAINER_BITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc_1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        acc_2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        input_inv_delta = tl.load(input_inv_delta_ptr)
        input_zero_point = tl.load(input_zero_point_ptr)
        weight_row_bytes: tl.constexpr = (
            in_features // 2 if CONTAINER_BITS == 4 else in_features
        )

        for start_k in range(0, in_features, BLOCK_K):
            offsets_k = start_k + tl.arange(0, BLOCK_K)
            inputs = tl.load(
                x_ptr + offsets_m[:, None] * in_features + offsets_k[None, :],
                mask=(offsets_m[:, None] < rows)
                & (offsets_k[None, :] < in_features),
                other=0.0,
            ).to(tl.float32)
            input_codes = tl.extra.cuda.libdevice.rint(inputs * input_inv_delta)
            input_codes = tl.maximum(
                0.0, tl.minimum(15.0, input_codes + input_zero_point)
            )
            centered_input = (input_codes - input_zero_point).to(tl.int8)
            if CONTAINER_BITS == 4:
                packed = tl.load(
                    weight_ptr
                    + offsets_n[None, :] * weight_row_bytes
                    + offsets_k[:, None] // 2,
                    mask=(offsets_n[None, :] < out_features)
                    & (offsets_k[:, None] < in_features),
                    other=0,
                ).to(tl.int32)
                codes = (packed >> ((offsets_k[:, None] & 1) * 4)) & 0x0F
            else:
                codes = tl.load(
                    weight_ptr
                    + offsets_n[None, :] * in_features
                    + offsets_k[:, None],
                    mask=(offsets_n[None, :] < out_features)
                    & (offsets_k[:, None] < in_features),
                    other=0,
                ).to(tl.int32)
            z1 = tl.load(
                zero_1_ptr + offsets_n,
                mask=offsets_n < out_features,
                other=0.0,
            )
            z2 = tl.load(
                zero_2_ptr + offsets_n,
                mask=offsets_n < out_features,
                other=0.0,
            )
            is_top = tl.load(
                top_mask_ptr + offsets_k,
                mask=offsets_k < in_features,
                other=0,
            ).to(tl.int1)
            w1 = tl.where(is_top[:, None], codes - z1[None, :], 0).to(tl.int8)
            w2 = tl.where(is_top[:, None], 0, codes - z2[None, :]).to(tl.int8)
            acc_1 += tl.dot(centered_input, w1)
            acc_2 += tl.dot(centered_input, w2)

        d1 = tl.load(
            delta_1_ptr + offsets_n,
            mask=offsets_n < out_features,
            other=0.0,
        )
        d2 = tl.load(
            delta_2_ptr + offsets_n,
            mask=offsets_n < out_features,
            other=0.0,
        )
        bias = tl.load(
            bias_ptr + offsets_n,
            mask=offsets_n < out_features,
            other=0.0,
        )
        output = (
            acc_1.to(tl.float32) * d1[None, :]
            + acc_2.to(tl.float32) * d2[None, :]
        )
        output = output * tl.load(input_delta_ptr) + bias[None, :]
        tl.store(
            output_ptr + offsets_m[:, None] * out_features + offsets_n[None, :],
            output,
            mask=(offsets_m[:, None] < rows)
            & (offsets_n[None, :] < out_features),
        )

    @triton.jit
    def _qkv_two_part_kernel(
        x_ptr,
        weight_ptr,
        delta_1_ptr,
        zero_1_ptr,
        delta_2_ptr,
        zero_2_ptr,
        top_mask_ptr,
        input_delta_ptr,
        input_inv_delta_ptr,
        input_zero_point_ptr,
        bias_ptr,
        output_ptr,
        rows: tl.constexpr,
        features: tl.constexpr,
        CONTAINER_BITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        combined_tile = tl.program_id(1)
        tiles_n: tl.constexpr = triton.cdiv(features, BLOCK_N)
        projection = combined_tile // tiles_n
        tile_n = combined_tile - projection * tiles_n
        offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offsets_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc_1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        acc_2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        input_inv_delta = tl.load(input_inv_delta_ptr)
        input_zero_point = tl.load(input_zero_point_ptr)
        weight_row_bytes: tl.constexpr = (
            features // 2 if CONTAINER_BITS == 4 else features
        )
        projection_weight_stride: tl.constexpr = features * weight_row_bytes
        for start_k in range(0, features, BLOCK_K):
            offsets_k = start_k + tl.arange(0, BLOCK_K)
            inputs = tl.load(
                x_ptr + offsets_m[:, None] * features + offsets_k[None, :],
                mask=(offsets_m[:, None] < rows) & (offsets_k[None, :] < features),
                other=0.0,
            ).to(tl.float32)
            input_codes = tl.extra.cuda.libdevice.rint(inputs * input_inv_delta)
            input_codes = tl.maximum(0.0, tl.minimum(15.0, input_codes + input_zero_point))
            centered_input = (input_codes - input_zero_point).to(tl.int8)
            if CONTAINER_BITS == 4:
                packed = tl.load(
                    weight_ptr
                    + projection * projection_weight_stride
                    + offsets_n[None, :] * weight_row_bytes
                    + offsets_k[:, None] // 2,
                    mask=(offsets_n[None, :] < features)
                    & (offsets_k[:, None] < features),
                    other=0,
                ).to(tl.int32)
                codes = (packed >> ((offsets_k[:, None] & 1) * 4)) & 0x0F
            else:
                codes = tl.load(
                    weight_ptr
                    + projection * projection_weight_stride
                    + offsets_n[None, :] * features
                    + offsets_k[:, None],
                    mask=(offsets_n[None, :] < features)
                    & (offsets_k[:, None] < features),
                    other=0,
                ).to(tl.int32)
            qparam_offsets = projection * features + offsets_n
            z1 = tl.load(zero_1_ptr + qparam_offsets, mask=offsets_n < features, other=0.0)
            z2 = tl.load(zero_2_ptr + qparam_offsets, mask=offsets_n < features, other=0.0)
            is_top = tl.load(
                top_mask_ptr + projection * features + offsets_k,
                mask=offsets_k < features,
                other=0,
            ).to(tl.int1)
            w1 = tl.where(is_top[:, None], codes - z1[None, :], 0).to(tl.int8)
            w2 = tl.where(is_top[:, None], 0, codes - z2[None, :]).to(tl.int8)
            acc_1 += tl.dot(centered_input, w1)
            acc_2 += tl.dot(centered_input, w2)
        qparam_offsets = projection * features + offsets_n
        d1 = tl.load(delta_1_ptr + qparam_offsets, mask=offsets_n < features, other=0.0)
        d2 = tl.load(delta_2_ptr + qparam_offsets, mask=offsets_n < features, other=0.0)
        bias = tl.load(bias_ptr + qparam_offsets, mask=offsets_n < features, other=0.0)
        output = (acc_1.to(tl.float32) * d1[None, :] + acc_2.to(tl.float32) * d2[None, :])
        output = output * tl.load(input_delta_ptr) + bias[None, :]
        output_offsets = (
            offsets_m[:, None] * (3 * features)
            + projection * features
            + offsets_n[None, :]
        )
        tl.store(
            output_ptr + output_offsets,
            output,
            mask=(offsets_m[:, None] < rows) & (offsets_n[None, :] < features),
        )


class RouteATritonLinear(nn.Module):
    """Direct packed INT4 × A4 linear kernel for single-part Route-A weights."""

    def __init__(
        self,
        artifact: RouteAArtifact,
        module_name: str,
        device: torch.device,
    ):
        super().__init__()
        if triton is None:
            raise RuntimeError("RouteATritonLinear requires Triton.")
        if device.type != "cuda":
            raise ValueError("RouteATritonLinear requires a CUDA device.")
        spec = artifact.spec(module_name)
        if len(spec.shape) != 2 or spec.two_part or spec.container_weight_bits not in (4, 8):
            raise ValueError(
                f"{module_name} is not a single-part packed W4 Route-A linear layer."
            )
        if spec.container_weight_bits == 4 and spec.shape[1] % 2:
            raise ValueError(f"{module_name} has odd K={spec.shape[1]}, unsupported by packed W4.")

        tensors = artifact.module_tensors(module_name)
        self.module_name = module_name
        self.in_features = int(spec.shape[1])
        self.out_features = int(spec.shape[0])
        self.logical_weight_bits = spec.logical_weight_bits
        self.container_weight_bits = spec.container_weight_bits
        self.register_buffer(
            "packed_weight", tensors["packed_weight"].to(device), persistent=False
        )
        self.register_buffer(
            "weight_delta",
            tensors["weight_delta"].float().reshape(-1).to(device),
            persistent=False,
        )
        self.register_buffer(
            "weight_zero_point",
            tensors["weight_zero_point"].float().reshape(-1).to(device),
            persistent=False,
        )
        self.register_buffer(
            "input_delta", tensors["input_delta"].float().to(device), persistent=False
        )
        self.register_buffer(
            "input_inv_delta",
            tensors["input_inv_delta"].float().to(device),
            persistent=False,
        )
        self.register_buffer(
            "input_zero_point",
            tensors["input_zero_point"].float().to(device),
            persistent=False,
        )
        self.register_buffer(
            "bias",
            tensors.get("bias", torch.zeros(self.out_features)).float().to(device),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = (*x.shape[:-1], self.out_features)
        flat = x.reshape(-1, self.in_features).contiguous()
        output = torch.empty(
            (flat.shape[0], self.out_features),
            device=x.device,
            dtype=x.dtype,
        )
        if self.container_weight_bits == 4 and self.in_features > 1024:
            block_m, block_n, block_k, num_warps = 32, 32, 64, 8
        elif self.container_weight_bits == 4:
            block_m, block_n, block_k, num_warps = 16, 64, 64, 8
        elif self.in_features > 1024:
            block_m, block_n, block_k, num_warps = 16, 64, 64, 8
        else:
            block_m, block_n, block_k, num_warps = 32, 64, 64, 8
        grid = (
            triton.cdiv(flat.shape[0], block_m),
            triton.cdiv(self.out_features, block_n),
        )
        kernel = (
            _w4a4_linear_kernel
            if self.container_weight_bits == 4
            else _w8a4_linear_kernel
        )
        kernel[grid](
            flat,
            self.packed_weight,
            self.weight_delta,
            self.weight_zero_point,
            self.input_delta,
            self.input_inv_delta,
            self.input_zero_point,
            self.bias,
            output,
            rows=flat.shape[0],
            out_features=self.out_features,
            in_features=self.in_features,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=3,
        )
        return output.reshape(original_shape)


class RouteATritonTwoPartLinear(nn.Module):
    """One-launch packed A4 linear with ERQ's two column partitions."""

    def __init__(
        self,
        artifact: RouteAArtifact,
        module_name: str,
        device: torch.device,
    ):
        super().__init__()
        if triton is None:
            raise RuntimeError("RouteATritonTwoPartLinear requires Triton.")
        if device.type != "cuda":
            raise ValueError("RouteATritonTwoPartLinear requires a CUDA device.")
        spec = artifact.spec(module_name)
        if (
            len(spec.shape) != 2
            or not spec.two_part
            or spec.container_weight_bits not in (4, 8)
        ):
            raise ValueError(
                f"{module_name} is not a two-part packed Route-A linear layer."
            )
        if spec.container_weight_bits == 4 and spec.shape[1] % 2:
            raise ValueError(
                f"{module_name} has odd K={spec.shape[1]}, unsupported by packed W4."
            )

        tensors = artifact.module_tensors(module_name)
        self.module_name = module_name
        self.in_features = int(spec.shape[1])
        self.out_features = int(spec.shape[0])
        self.container_weight_bits = spec.container_weight_bits
        self.register_buffer(
            "packed_weight", tensors["packed_weight"].to(device), persistent=False
        )
        for target, source in (
            ("delta_1", "weight_delta"),
            ("zero_1", "weight_zero_point"),
            ("delta_2", "weight_delta_2"),
            ("zero_2", "weight_zero_point_2"),
            ("bias", "bias"),
        ):
            self.register_buffer(
                target,
                tensors[source].float().reshape(-1).to(device),
                persistent=False,
            )
        mask = torch.zeros(self.in_features, dtype=torch.uint8)
        mask[tensors["top_indices"].long()] = 1
        self.register_buffer("top_mask", mask.to(device), persistent=False)
        for name in ("input_delta", "input_inv_delta", "input_zero_point"):
            self.register_buffer(
                name, tensors[name].float().to(device), persistent=False
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = (*x.shape[:-1], self.out_features)
        flat = x.reshape(-1, self.in_features).contiguous()
        output = torch.empty(
            (flat.shape[0], self.out_features),
            device=x.device,
            dtype=x.dtype,
        )
        block_m, block_n, block_k, num_warps = 32, 64, 64, 4
        grid = (
            triton.cdiv(flat.shape[0], block_m),
            triton.cdiv(self.out_features, block_n),
        )
        _two_part_linear_kernel[grid](
            flat,
            self.packed_weight,
            self.delta_1,
            self.zero_1,
            self.delta_2,
            self.zero_2,
            self.top_mask,
            self.input_delta,
            self.input_inv_delta,
            self.input_zero_point,
            self.bias,
            output,
            rows=flat.shape[0],
            out_features=self.out_features,
            in_features=self.in_features,
            CONTAINER_BITS=self.container_weight_bits,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=3,
        )
        return output.reshape(original_shape)


class RouteATritonQKV(nn.Module):
    """One-launch packed two-part Q/K/V projection."""

    def __init__(
        self,
        artifact: RouteAArtifact,
        module_names: tuple[str, str, str],
        device: torch.device,
    ):
        super().__init__()
        specs = [artifact.spec(name) for name in module_names]
        if any(not spec.two_part or len(spec.shape) != 2 for spec in specs):
            raise ValueError("Fused Route-A QKV requires three two-part linear weights.")
        if len({spec.container_weight_bits for spec in specs}) != 1:
            raise ValueError("Fused Route-A QKV requires one shared container precision.")
        self.features = int(specs[0].shape[0])
        self.container_bits = specs[0].container_weight_bits
        tensors = [artifact.module_tensors(name) for name in module_names]
        self.register_buffer(
            "packed_weight",
            torch.cat([item["packed_weight"] for item in tensors]).to(device),
            persistent=False,
        )
        for target, source in (
            ("delta_1", "weight_delta"),
            ("zero_1", "weight_zero_point"),
            ("delta_2", "weight_delta_2"),
            ("zero_2", "weight_zero_point_2"),
            ("bias", "bias"),
        ):
            self.register_buffer(
                target,
                torch.stack([item[source].float().reshape(-1) for item in tensors]).to(device),
                persistent=False,
            )
        masks = []
        for item in tensors:
            mask = torch.zeros(self.features, dtype=torch.uint8)
            mask[item["top_indices"].long()] = 1
            masks.append(mask)
        self.register_buffer("top_mask", torch.stack(masks).to(device), persistent=False)
        for name in ("input_delta", "input_inv_delta", "input_zero_point"):
            self.register_buffer(name, tensors[0][name].float().to(device), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = x.reshape(-1, self.features).contiguous()
        output = torch.empty(
            (flat.shape[0], 3 * self.features), device=x.device, dtype=x.dtype
        )
        if self.container_bits == 4:
            block_m, block_n, block_k, num_warps = 64, 64, 64, 8
        else:
            block_m, block_n, block_k, num_warps = 32, 128, 64, 8
        grid = (
            triton.cdiv(flat.shape[0], block_m),
            3 * triton.cdiv(self.features, block_n),
        )
        _qkv_two_part_kernel[grid](
            flat,
            self.packed_weight,
            self.delta_1,
            self.zero_1,
            self.delta_2,
            self.zero_2,
            self.top_mask,
            self.input_delta,
            self.input_inv_delta,
            self.input_zero_point,
            self.bias,
            output,
            rows=flat.shape[0],
            features=self.features,
            CONTAINER_BITS=self.container_bits,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=3,
        )
        output = output.reshape(*x.shape[:-1], 3 * self.features)
        return output.split(self.features, dim=-1)
