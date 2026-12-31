import math
import warnings
from math import sqrt

import numpy as np
import torch
import torch.nn as nn
from loguru import logger


sqrt_2 = sqrt(2.0)
_MAX_CALIBRATION_VALUES = 2_000_000


def _uniformly_subsample_rows(x_2d: torch.Tensor, max_values: int) -> torch.Tensor:
    """Deterministically cap a row-wise calibration matrix with uniform strides."""
    if x_2d.numel() <= max_values:
        return x_2d
    rows, samples = x_2d.shape
    max_samples_per_row = max(1, max_values // rows)
    stride = max(1, math.ceil(samples / max_samples_per_row))
    return x_2d[:, ::stride]


def _require_same_device(
    *, x: torch.Tensor, t: torch.Tensor, name: str
) -> torch.Tensor:
    if t.device != x.device:
        raise RuntimeError(
            f"ERQ quantizer device mismatch: {name} is on {t.device} but input is on {x.device}. "
            "Move the model/quantizers to the input device before running forward."
        )
    return t


def _is_compiling() -> bool:
    """Return True if currently under torch.compile graph capture."""
    try:
        import torch.compiler  # type: ignore

        return bool(torch.compiler.is_compiling())  # type: ignore[attr-defined]
    except Exception:
        try:
            import torch._dynamo  # type: ignore

            return bool(torch._dynamo.is_compiling())  # type: ignore[attr-defined]
        except Exception:
            return False


def _dynamo_disable(fn):
    """Decorator to disable Dynamo capture for a function; no-op if unavailable."""
    try:
        from torch._dynamo import disable as _disable  # type: ignore

        return _disable(fn)
    except Exception:
        return fn


def lp_loss(pred, tgt, p=2.0, reduction="none"):
    """
    loss function measured in L_p Norm
    """
    if reduction == "none":
        return (pred - tgt).abs().pow(p).sum(1).mean()
    else:
        return (pred - tgt).abs().pow(p).mean()


def _finite_like(x: torch.Tensor, *, limit: float = 1.0e6) -> torch.Tensor:
    """Replace non-finite values without a GPU-to-host synchronization."""
    return torch.nan_to_num(x, nan=0.0, posinf=limit, neginf=-limit)


class StraightThroughEstimator(torch.autograd.Function):
    """
    Straight-Through Estimator for Quantization.
    Forward pass uses clamped/rounded values.
    Backward pass uses identity gradient.
    """

    @staticmethod
    def forward(ctx, x, x_quant):
        return x_quant

    @staticmethod
    def backward(ctx, grad_outputs):
        return grad_outputs, None


ste_apply = StraightThroughEstimator.apply


class UniformQuantizer(nn.Module):
    """
    PyTorch module for asymmetric uniform quantization with STE.

    :param n_bits: number of bits for quantization
    :param channel_wise: if True, compute scale and zero_point per channel
    :param is_act: if True, indicates activation quantization (affects percentile search range)
    :param two_part: if True, enables two-part quantization for outliers
    :param split_quantization: if True, enables sign-based split quantization for the outlier part
        (requires two_part=True)
    """

    def __init__(
        self,
        n_bits: int = 8,
        channel_wise: bool = False,
        is_act: bool = False,
        two_part: bool = False,
        split_quantization: bool = False,
        sanitize_inputs: bool = False,
    ):
        super(UniformQuantizer, self).__init__()
        assert 2 <= n_bits <= 8, "bitwidth not supported"
        self.n_bits = n_bits
        # Keep n_levels as a pure Python int to avoid GPU scalar .item() syncs.
        self.n_levels: int = 2**self.n_bits
        self.register_buffer("delta", torch.tensor(1.0), persistent=True)
        self.register_buffer("inv_delta", torch.tensor(1.0), persistent=True)
        self.register_buffer("zero_point", torch.tensor(0.0), persistent=True)
        self.register_buffer(
            "inited", torch.zeros(1)
        )

        self.channel_wise: bool = bool(channel_wise)
        self.is_act = is_act
        self.two_part = two_part
        self.split_quantization = split_quantization and self.two_part
        # Per-operation finite checks synchronize the GPU.
        self.sanitize_inputs = bool(sanitize_inputs)
        self.fast_infer = True
        # Python-side init flag to avoid tensor.item() checks in forward under compile
        self._python_inited: bool = False

        if self.two_part:
            self.register_buffer("delta_2", torch.tensor(1.0), persistent=True)
            self.register_buffer("inv_delta_2", torch.tensor(1.0), persistent=True)
            self.register_buffer("zero_point_2", torch.tensor(0.0), persistent=True)
            self.register_buffer(
                "unique_top_indices", torch.tensor([]), persistent=True
            )
            self.register_buffer(
                "unique_nottop_indices", torch.tensor([]), persistent=True
            )

    def __repr__(self):
        s = super(UniformQuantizer, self).__repr__()
        s = f"({s} n_bits={self.n_bits}, inited={self.inited.item()}, channel_wise={self.channel_wise},"
        s += f"two_part={self.two_part}, split_quantization={self.split_quantization})"

        return s

    def reset_bits(self, n_bits: int):
        assert 2 <= n_bits <= 8, "New bitwidth not supported"
        device = self.delta.device if hasattr(self, "delta") else torch.device("cpu")
        self.n_bits = n_bits
        self.n_levels = 2**self.n_bits
        for name in ["delta", "inv_delta", "zero_point", "inited"]:
            if hasattr(self, name):
                delattr(self, name)
        self.register_buffer("delta", torch.tensor(1.0, device=device))
        self.register_buffer("inv_delta", torch.tensor(1.0, device=device))
        self.register_buffer("zero_point", torch.tensor(0.0, device=device))
        self.register_buffer("inited", torch.zeros(1, device=device))
        if self.two_part:
            for name in [
                "delta_2",
                "inv_delta_2",
                "zero_point_2",
                "unique_top_indices",
                "unique_nottop_indices",
            ]:
                if hasattr(self, name):
                    delattr(self, name)
            self.register_buffer("delta_2", torch.tensor(1.0, device=device))
            self.register_buffer("inv_delta_2", torch.tensor(1.0, device=device))
            self.register_buffer("zero_point_2", torch.tensor(0.0, device=device))
            self.register_buffer(
                "unique_top_indices",
                torch.tensor([], dtype=torch.long, device=device),
            )
            self.register_buffer(
                "unique_nottop_indices",
                torch.tensor([], dtype=torch.long, device=device),
            )
        self._python_inited = False
        logger.info("Quantizer reset to {} bits. Requires re-initialization.", n_bits)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Allow loading older checkpoints that stored n_levels/_channel_wise as buffers.
        n_levels_key = f"{prefix}n_levels"
        if n_levels_key in state_dict:
            n_levels_i = int(torch.as_tensor(state_dict.pop(n_levels_key)).cpu().item())
            if n_levels_i <= 0 or (n_levels_i & (n_levels_i - 1)) != 0:
                raise ValueError(f"Invalid n_levels in checkpoint: {n_levels_i}")
            self.n_levels = n_levels_i
            inferred_bits = int(round(math.log2(n_levels_i)))
            if 2 <= inferred_bits <= 8:
                self.n_bits = inferred_bits

        channel_wise_key = f"{prefix}_channel_wise"
        if channel_wise_key in state_dict:
            self.channel_wise = bool(
                torch.as_tensor(state_dict.pop(channel_wise_key)).cpu().item()
            )

        device = self.delta.device if hasattr(self, "delta") else torch.device("cpu")

        def _load_buffer(name, default):
            key = f"{prefix}{name}"
            if key in state_dict:
                # Clone shared QKV values to keep checkpoint buffers independent.
                buf = state_dict[key].detach().clone()
                delattr(self, name) if hasattr(self, name) else None
                self.register_buffer(name, buf)
                return True
            else:
                self.register_buffer(name, default)
                return False

        inited_flag = True
        inited_flag &= _load_buffer("delta", torch.tensor(1.0, device=device))
        inited_flag &= _load_buffer("zero_point", torch.tensor(0.0, device=device))
        if hasattr(self, "delta"):
            delattr(self, "inv_delta") if hasattr(self, "inv_delta") else None
            self.register_buffer("inv_delta", (1.0 / self.delta).clone())
        else:
            self.register_buffer("inv_delta", torch.tensor(1.0, device=device))
        if self.two_part:
            inited_flag &= _load_buffer("delta_2", torch.tensor(1.0, device=device))
            inited_flag &= _load_buffer(
                "zero_point_2", torch.tensor(0.0, device=device)
            )
            if hasattr(self, "delta_2"):
                delattr(self, "inv_delta_2") if hasattr(self, "inv_delta_2") else None
                self.register_buffer("inv_delta_2", (1.0 / self.delta_2).clone())
            else:
                self.register_buffer("inv_delta_2", torch.tensor(1.0, device=device))
            _load_buffer(
                "unique_top_indices",
                torch.tensor([], dtype=torch.long, device=device),
            )
            _load_buffer(
                "unique_nottop_indices",
                torch.tensor([], dtype=torch.long, device=device),
            )
        if f"{prefix}inited" in state_dict:
            inited_val = state_dict[f"{prefix}inited"]
            if hasattr(self, "inited"):
                if (
                    self.inited.shape != inited_val.shape
                    or self.inited.dtype != inited_val.dtype
                ):
                    delattr(self, "inited")
            self.register_buffer("inited", inited_val.clone())
        else:
            if hasattr(self, "inited"):
                self.inited.fill_(0)
            else:
                self.register_buffer("inited", torch.zeros(1, device=device))
            inited_flag = False

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if not inited_flag:
            self.inited.fill_(0)
        try:
            self._python_inited = bool(
                torch.as_tensor(self.inited).detach().cpu().item()
            )
        except Exception as exc:
            logger.debug("Failed to sync _python_inited from buffer: {}", str(exc))
            self._python_inited = False

    def _apply_quant_no_ste(self, x, delta, inv_delta, zero_point, n_levels, round_fn):
        """Helper: quantize then dequantize with given rounding (no STE)."""

        if self.sanitize_inputs:
            x = _finite_like(x)
        x_int = round_fn(x * inv_delta) + zero_point
        x_clamped = torch.clamp(x_int, 0, n_levels - 1)
        return (x_clamped - zero_point) * delta

    def _init_two_part(self, x):
        """Initialize two-part quantization parameters."""

        def _set_buffer(name: str, value: torch.Tensor):
            if hasattr(self, name):
                buf = getattr(self, name)
                if isinstance(buf, torch.Tensor) and (
                    buf.shape == value.shape
                    and buf.dtype == value.dtype
                    and buf.device == value.device
                ):
                    buf.copy_((value) if value.is_contiguous() else value.contiguous())
                    return
                else:
                    try:
                        delattr(self, name)
                    except AttributeError as exc:
                        raise RuntimeError(
                            f"Failed to delete existing buffer '{name}' before re-registering it."
                        ) from exc
            self.register_buffer(name, value.clone().contiguous(), persistent=True)

        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype

        x_flat = x.reshape(batch_size, -1)
        pos_mask = x_flat > 0
        neg_mask = x_flat < 0

        def _nanquantile(values: torch.Tensor, q: float, dim: int):
            if hasattr(torch, "nanquantile"):
                return torch.nanquantile(values, q, dim=dim)
            outs = []
            for i in range(values.shape[0]):
                valid = values[i][~torch.isnan(values[i])]
                if valid.numel() == 0:
                    outs.append(
                        torch.tensor(
                            float("nan"), device=values.device, dtype=values.dtype
                        )
                    )
                else:
                    outs.append(torch.quantile(valid, q))
            return torch.stack(outs, dim=0)

        pos_vals = x_flat.masked_fill(~pos_mask, float("nan"))
        neg_vals = x_flat.masked_fill(~neg_mask, float("nan"))

        pos_thr = _nanquantile(pos_vals, 0.99, dim=1)
        neg_thr = _nanquantile(neg_vals, 0.01, dim=1)

        pos_thr = torch.where(
            torch.isnan(pos_thr),
            torch.tensor(float("inf"), device=device, dtype=dtype),
            pos_thr,
        )
        neg_thr = torch.where(
            torch.isnan(neg_thr),
            torch.tensor(float("-inf"), device=device, dtype=dtype),
            neg_thr,
        )

        view_shape = (batch_size,) + (1,) * (x.dim() - 1)
        pos_thr_b = pos_thr.view(view_shape)
        neg_thr_b = neg_thr.view(view_shape)

        mask_outlier = (x > pos_thr_b) | (x < neg_thr_b)
        if x.dim() > 2:
            reduce_dims = tuple(range(2, x.dim()))
            mask_per_channel = mask_outlier.any(dim=reduce_dims)
        else:
            mask_per_channel = mask_outlier  # shape (B, C) or (B, L)

        freq = mask_per_channel.sum(dim=0)

        feature_dim_size = x.shape[1] if x.dim() > 1 else x.shape[0]
        top_n = feature_dim_size // 20 if feature_dim_size > 0 else 0

        if top_n > 0 and freq.numel() > 0:
            top_indices = torch.topk(freq, top_n, largest=True).indices
            _set_buffer("unique_top_indices", top_indices.to(torch.long))
            all_idx = torch.arange(feature_dim_size, device=device)
            mask = torch.ones(feature_dim_size, dtype=torch.bool, device=device)
            mask[top_indices] = False
            _set_buffer("unique_nottop_indices", all_idx[mask].clone().detach().long())
        else:
            _set_buffer(
                "unique_top_indices",
                torch.tensor([], device=device, dtype=torch.long, requires_grad=False),
            )
            all_idx = (
                torch.arange(feature_dim_size, device=device)
                if feature_dim_size > 0
                else torch.tensor([], device=device, dtype=torch.long)
            )
            _set_buffer("unique_nottop_indices", all_idx.clone().detach().long())

        if self.unique_top_indices.numel() > 0:
            x1_slice = (
                x[:, self.unique_top_indices]
                if x.dim() > 1
                else x[self.unique_top_indices]
            )
            d1, z1 = self.init_quantization_scale(x1_slice, self.channel_wise)
        else:
            empty_slice_shape = (x.shape[0], 0) if x.dim() > 1 else (0,)
            empty_x1_slice = torch.empty(
                empty_slice_shape, device=x.device, dtype=x.dtype
            )
            d1, z1 = self.init_quantization_scale(empty_x1_slice, self.channel_wise)

        if self.unique_nottop_indices.numel() > 0:
            x2_slice = (
                x[:, self.unique_nottop_indices]
                if x.dim() > 1
                else x[self.unique_nottop_indices]
            )
            d2, z2 = self.init_quantization_scale(x2_slice, self.channel_wise)
        else:
            empty_slice_shape = (x.shape[0], 0) if x.dim() > 1 else (0,)
            empty_x2_slice = torch.empty(
                empty_slice_shape, device=x.device, dtype=x.dtype
            )
            d2, z2 = self.init_quantization_scale(empty_x2_slice, self.channel_wise)

        d1_t = (
            d1
            if isinstance(d1, torch.Tensor)
            else torch.tensor(d1, device=x.device, dtype=x.dtype)
        )
        z1_t = (
            z1
            if isinstance(z1, torch.Tensor)
            else torch.tensor(z1, device=x.device, dtype=x.dtype)
        )
        d2_t = (
            d2
            if isinstance(d2, torch.Tensor)
            else torch.tensor(d2, device=x.device, dtype=x.dtype)
        )
        z2_t = (
            z2
            if isinstance(z2, torch.Tensor)
            else torch.tensor(z2, device=x.device, dtype=x.dtype)
        )

        _set_buffer("delta", d1_t)
        _set_buffer(
            "inv_delta",
            torch.where(
                self.delta == 0, self.delta.new_tensor(1e-10), 1.0 / self.delta
            ),
        )
        _set_buffer("zero_point", z1_t)

        _set_buffer("delta_2", d2_t)
        _set_buffer(
            "inv_delta_2",
            torch.where(
                self.delta_2 == 0, self.delta_2.new_tensor(1e-10), 1.0 / self.delta_2
            ),
        )
        _set_buffer("zero_point_2", z2_t)

        self.inited.fill_(1)
        self._python_inited = True

    def _quant_two_part(self, x, round_fn, index):
        """Quantize and dequantize in two parts (no STE here, applied in forward)."""
        out = torch.empty_like(x)
        assert index is None, "Indexing not supported for two-part quantization."
        x1 = (
            x[:, self.unique_top_indices] if x.dim() > 1 else x[self.unique_top_indices]
        )
        d1 = _require_same_device(x=x, t=self.delta, name="delta")
        z1 = _require_same_device(x=x, t=self.zero_point, name="zero_point")
        inv1 = _require_same_device(x=x, t=self.inv_delta, name="inv_delta")
        lvl1 = (self.n_levels // 2) if self.split_quantization else self.n_levels
        dq1 = self._apply_quant_no_ste(
            x1, d1, inv1, z1, lvl1, round_fn
        )

        if x.dim() > 1:
            out[:, self.unique_top_indices] = dq1
        else:
            out[self.unique_top_indices] = dq1

        x2 = (
            x[:, self.unique_nottop_indices]
            if x.dim() > 1
            else x[self.unique_nottop_indices]
        )
        d2 = _require_same_device(x=x, t=self.delta_2, name="delta_2")
        z2 = _require_same_device(x=x, t=self.zero_point_2, name="zero_point_2")
        inv2 = _require_same_device(x=x, t=self.inv_delta_2, name="inv_delta_2")
        dq2 = self._apply_quant_no_ste(x2, d2, inv2, z2, self.n_levels, round_fn)
        if x.dim() > 1:
            out[:, self.unique_nottop_indices] = dq2
        else:
            out[self.unique_nottop_indices] = dq2
        return out

    def forward(self, x: torch.Tensor, round_way="round", index=None):
        if not self._python_inited:
            if _is_compiling():
                raise RuntimeError(
                    "UniformQuantizer not calibrated during torch.compile capture. "
                    "Call quantizer.calibrate(sample) before compiling the model."
                )
            else:
                self.calibrate(x)

        round_fn = {"round": torch.round, "floor": torch.floor, "ceil": torch.ceil}.get(
            round_way, None
        )
        if round_fn is None:
            raise ValueError(f"Unknown rounding method: {round_way}")

        if not self.two_part:
            delta_local = _require_same_device(x=x, t=self.delta, name="delta")
            inv_delta_local = _require_same_device(
                x=x, t=self.inv_delta, name="inv_delta"
            )
            zp_local = _require_same_device(x=x, t=self.zero_point, name="zero_point")
            current_delta = delta_local if index is None else delta_local[index]
            current_inv_delta = (
                inv_delta_local if index is None else inv_delta_local[index]
            )
            current_zero_point = zp_local if index is None else zp_local[index]
            x_quant = self._apply_quant_no_ste(
                x,
                current_delta,
                current_inv_delta,
                current_zero_point,
                self.n_levels,
                round_fn,
            )
        else:
            x_quant = self._quant_two_part(x, round_fn, index)
        if (
            self.fast_infer
            and (not self.training)
            and (not x.requires_grad or torch.is_inference_mode_enabled())
        ):
            return x_quant
        output = ste_apply(x, x_quant)
        return output

    @_dynamo_disable
    def calibrate(self, x: torch.Tensor):
        """Calibrate quantization parameters using a sample tensor x. Runs outside compile graph."""
        if self._python_inited:
            return
        with torch.no_grad():
            if self.two_part:
                self._init_two_part(x)
            else:
                def _set_buffer(name: str, value: torch.Tensor):
                    if hasattr(self, name):
                        buf = getattr(self, name)
                        if isinstance(buf, torch.Tensor) and (
                            buf.shape == value.shape
                            and buf.dtype == value.dtype
                            and buf.device == value.device
                        ):
                            buf.copy_(
                                value if value.is_contiguous() else value.contiguous()
                            )
                            return
                        else:
                            try:
                                delattr(self, name)
                            except AttributeError as exc:
                                raise RuntimeError(
                                    f"Failed to delete existing buffer '{name}' before re-registering it."
                                ) from exc
                    self.register_buffer(
                        name, value.clone().contiguous(), persistent=True
                    )

                d, z = self.init_quantization_scale(x, self.channel_wise)
                d_t = (
                    d
                    if isinstance(d, torch.Tensor)
                    else torch.tensor(d, device=x.device, dtype=x.dtype)
                )
                z_t = (
                    z
                    if isinstance(z, torch.Tensor)
                    else torch.tensor(z, device=x.device, dtype=x.dtype)
                )
                _set_buffer("delta", d_t)
                _set_buffer(
                    "inv_delta",
                    torch.where(
                        self.delta == 0, self.delta.new_tensor(1e-10), 1.0 / self.delta
                    ),
                )
                _set_buffer("zero_point", z_t)
                self.inited.fill_(1)
                self._python_inited = True

    def get_quantization_params(self, x, channel_wise):
        """Calculate percentile-optimal qparams without scalar GPU syncs."""
        if x.numel() == 0:
            return x.new_tensor(1e-10), x.new_tensor(0.0)
        delta, zero_point = self._get_quantization_params_2d(x.detach().reshape(1, -1))
        return delta[0], zero_point[0]

    def _get_quantization_params_2d(self, x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized percentile search for rows shaped ``(channels, samples)``."""
        if x_2d.ndim != 2:
            raise ValueError(f"Expected a 2D calibration tensor, got {tuple(x_2d.shape)}")
        if x_2d.shape[1] == 0:
            channels = x_2d.shape[0]
            return x_2d.new_full((channels,), 1e-10), x_2d.new_zeros(channels)

        # CUDA quantile requires FP32 or FP64 inputs.
        work = _finite_like(x_2d.detach()).float()
        # Stride uniformly across channels to stay within the CUDA quantile size limit.
        work = _uniformly_subsample_rows(work, _MAX_CALIBRATION_VALUES)
        use_abs = self.split_quantization
        range_data = work.abs() if use_abs else work
        search_range = (0.999, 0.9999, 0.99999) if self.is_act else (0.99, 0.995, 0.999, 0.9995, 0.9999, 1.0)
        percentiles = torch.tensor(search_range, device=work.device, dtype=work.dtype)

        upper = torch.quantile(range_data, percentiles, dim=1)
        if use_abs:
            lower = torch.zeros_like(upper)
        else:
            lower = torch.quantile(range_data, 1.0 - percentiles, dim=1)

        q_levels = (self.n_levels // 2) if use_abs else self.n_levels
        q_max = q_levels - 1
        best_score = work.new_full((work.shape[0],), float("inf"))
        best_delta = work.new_ones(work.shape[0])
        best_zero_point = work.new_zeros(work.shape[0])

        for candidate_idx in range(len(search_range)):
            min_value = lower[candidate_idx]
            max_value = upper[candidate_idx]
            delta = ((max_value - min_value) / (q_max + 1e-9)).clamp_min(1e-10)
            if use_abs:
                zero_point = torch.zeros_like(delta)
                quant_int = torch.round(work.abs() / delta[:, None]).clamp_(0, q_max)
                quantized = torch.sign(work) * quant_int * delta[:, None]
            else:
                zero_point = torch.round(-min_value / delta).clamp_(0, q_max)
                quant_int = (torch.round(work / delta[:, None]) + zero_point[:, None]).clamp_(0, q_max)
                quantized = (quant_int - zero_point[:, None]) * delta[:, None]
            score = (work - quantized).square().mean(dim=1)
            better = score < best_score
            best_score = torch.where(better, score, best_score)
            best_delta = torch.where(better, delta, best_delta)
            best_zero_point = torch.where(better, zero_point, best_zero_point)

        return best_delta.to(dtype=x_2d.dtype), best_zero_point.to(dtype=x_2d.dtype)

    def init_quantization_scale(self, x: torch.Tensor, channel_wise: bool = False):
        """Initializes quantization scale (delta) and zero-point."""
        if channel_wise:
            x_clone = x.clone().detach()
            n_dim = x.dim()
            channel_dim = 0
            if n_dim > 0:
                n_channels = x.shape[channel_dim]
                reshape_dims = [-1] + [1] * (
                    n_dim - 1
                )
            else:
                n_channels = 0
                reshape_dims = []

            if self.is_act:
                if n_dim == 3:  # (batch, seq_len, features) -> channel is last dim
                    channel_dim = 2
                    reshape_dims = [1, 1, -1]
                elif n_dim == 4:  # (batch, channels, height, width) -> channel is dim 1
                    channel_dim = 1
                    reshape_dims = [1, -1, 1, 1]
                elif n_dim == 2:  # (batch, features) -> channel is last dim
                    channel_dim = 1
                    reshape_dims = [1, -1]
                elif n_dim <= 1:
                    warnings.warn(
                        (
                            f"Channel-wise quantization requested for activation tensor with dim {n_dim}. "
                            "Falling back to per-tensor."
                        ),
                        stacklevel=2,
                    )
                    return self.get_quantization_params(x, channel_wise=False)
                else:
                    raise NotImplementedError(
                        f"Unsupported tensor shape for activation channel-wise: {x.shape}"
                    )
                n_channels = x.shape[channel_dim]

            elif n_dim < 1:
                warnings.warn(
                    f"Channel-wise quantization requested for tensor with dim {n_dim}. Falling back to per-tensor.",
                    stacklevel=2,
                )
                return self.get_quantization_params(x, channel_wise=False)

            if n_channels == 0 or x.numel() == 0:
                return torch.empty((0,), device=x.device, dtype=x.dtype), torch.empty(
                    (0,), device=x.device, dtype=x.dtype
                )

            channel_data = x_clone.movedim(channel_dim, 0).reshape(n_channels, -1)
            delta, zero_point = self._get_quantization_params_2d(channel_data)

            if reshape_dims:
                delta = delta.view(reshape_dims)
                zero_point = zero_point.view(reshape_dims)

        else:
            delta, zero_point = self.get_quantization_params(x, channel_wise=False)

        return delta, zero_point

    def quantize_no_ste_range(self, x, max_val, min_val, n_levels, use_abs):
        """Helper for get_quantization_params: Performs quantization based on min/max range."""
        if n_levels <= 1:
            return x

        q_levels = n_levels - 1
        delta = (max_val - min_val) / (q_levels + 1e-9)
        delta = torch.where(
            delta.abs() < 1e-10, torch.sign(delta) * 1e-10 + 1e-10, delta
        )

        if use_abs:
            zero_point = torch.tensor(0.0, device=x.device, dtype=torch.float)
            x_int = torch.round(torch.abs(x) / delta)
            x_quant = torch.clamp(x_int, 0, q_levels)
            x_float_q_abs = x_quant * delta
            x_float_q = torch.sign(x) * x_float_q_abs
        else:
            zero_point = (-min_val / delta).round()
            zero_point = torch.clamp(zero_point, 0, q_levels)
            x_int = torch.round(x / delta)
            x_quant = torch.clamp(
                x_int + zero_point, 0, q_levels
            )
            x_float_q = (x_quant - zero_point) * delta

        return x_float_q


class LogSqrt2Quantizer(nn.Module):
    """
    Logarithmic quantizer with base sqrt(2) and STE.
    :param n_bits: number of bit for quantization
    :param channel_wise: if True, compute scale in each channel (Currently only per-tensor supported)
    :param is_act: if True, indicates activation quantization (Not used in current logic)
    """

    def __init__(
        self,
        n_bits: int = 8,
        channel_wise: bool = False,
        is_act: bool = False,
        sanitize_inputs: bool = False,
    ):
        super(LogSqrt2Quantizer, self).__init__()
        assert 2 <= n_bits <= 8, "bitwidth not supported"
        self.n_bits = n_bits
        self.n_levels: int = 2**self.n_bits
        self.register_buffer("delta", torch.tensor(1e-9), persistent=True)
        self.register_buffer("inv_delta", torch.tensor(1e9), persistent=True)
        self.register_buffer(
            "inited", torch.zeros(1)
        )
        self.channel_wise = channel_wise
        self.sanitize_inputs = bool(sanitize_inputs)
        if self.channel_wise:
            warnings.warn(
                "LogSqrt2Quantizer currently only supports per-tensor initialization and quantization.",
                stacklevel=2,
            )
            self.channel_wise = False

        self.register_buffer("SQRT2", torch.tensor(np.sqrt(2.0), dtype=torch.float32))
        # Precompute LUT for sqrt(2)^(-level) to avoid per-element pow in forward
        levels = torch.arange(self.n_levels, dtype=torch.float32)
        self.register_buffer(
            "_lut_sqrt2_neg_pow", self.SQRT2.pow(-levels), persistent=True
        )
        self.fast_infer = True
        self._python_inited: bool = False

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        n_levels_key = f"{prefix}n_levels"
        if n_levels_key in state_dict:
            n_levels_i = int(torch.as_tensor(state_dict.pop(n_levels_key)).cpu().item())
            if n_levels_i <= 0 or (n_levels_i & (n_levels_i - 1)) != 0:
                raise ValueError(f"Invalid n_levels in checkpoint: {n_levels_i}")
            self.n_levels = n_levels_i
            inferred_bits = int(round(math.log2(n_levels_i)))
            if 2 <= inferred_bits <= 8:
                self.n_bits = inferred_bits

        params_present_for_inited = True

        inited_key = f"{prefix}inited"
        if inited_key in state_dict:
            inited_val = state_dict[inited_key]
            if hasattr(self, "inited"):
                delattr(self, "inited")
            self.register_buffer("inited", inited_val.clone())
        else:
            if hasattr(self, "inited"):
                delattr(self, "inited")
            self.register_buffer(
                "inited", torch.zeros(1, device=self.delta.device).bool()
            )
            params_present_for_inited = False

        if f"{prefix}delta" not in state_dict:
            params_present_for_inited = False
        else:
            self.delta.data = state_dict[f"{prefix}delta"].clone()
            self.inv_delta.data = torch.where(
                self.delta == 0,
                torch.tensor(1e-9, device=self.delta.device, dtype=self.delta.dtype),
                1.0 / self.delta,
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

        if not params_present_for_inited:
            self.inited.fill_(0)
        n_levels = int(self.n_levels)
        levels = torch.arange(n_levels, dtype=torch.float32, device=self.SQRT2.device)
        self._lut_sqrt2_neg_pow = self.SQRT2.pow(-levels)
        try:
            self._python_inited = bool(
                torch.as_tensor(self.inited).detach().cpu().item()
            )
        except Exception as exc:
            logger.debug(
                "Failed to sync LogSqrt2Quantizer _python_inited from buffer: {}",
                str(exc),
            )
            self._python_inited = False

    def __repr__(self):
        s = super(LogSqrt2Quantizer, self).__repr__()
        s = f"({s} n_bits={self.n_bits}, inited={self.inited.item()}, channel_wise={self.channel_wise}),"
        return s

    def reset_bits(self, n_bits: int):
        """
        Resets the quantizer to use a new number of bits.
        Requires re-initialization during the next forward pass.

        :param n_bits: The new number of bits for quantization.
        """
        assert 2 <= n_bits <= 8, "New bitwidth not supported"
        self.n_bits = n_bits
        self.n_levels = 2**self.n_bits

        self.delta.data = torch.tensor(
            1e-9, device=self.delta.device, dtype=self.delta.dtype
        )
        self.inv_delta.data = torch.tensor(
            1e9, device=self.inv_delta.device, dtype=self.inv_delta.dtype
        )

        n_levels = int(self.n_levels)
        levels = torch.arange(n_levels, dtype=torch.float32, device=self.SQRT2.device)
        self._lut_sqrt2_neg_pow = self.SQRT2.pow(-levels)

        self.inited.fill_(0)
        self._python_inited = False
        logger.info(
            "LogSqrt2Quantizer reset to {} bits. Requires re-initialization.", n_bits
        )

    def forward(self, x: torch.Tensor):
        if not self._python_inited:
            if _is_compiling():
                raise RuntimeError(
                    "LogSqrt2Quantizer not calibrated during torch.compile capture. "
                    "Call quantizer.calibrate(sample) before compiling the model."
                )
            else:
                self.calibrate(x)

        delta_local = _require_same_device(x=x, t=self.delta, name="log_delta")
        inv_delta_local = _require_same_device(
            x=x, t=self.inv_delta, name="log_inv_delta"
        )
        lut_local = _require_same_device(x=x, t=self._lut_sqrt2_neg_pow, name="log_lut")
        x_quant = self.quantize_no_ste(x, delta_local, inv_delta_local, lut_local)

        if (
            self.fast_infer
            and (not self.training)
            and (not x.requires_grad or torch.is_inference_mode_enabled())
        ):
            return x_quant
        output = ste_apply(x, x_quant)
        return output

    @_dynamo_disable
    def calibrate(self, x: torch.Tensor):
        """Calibrate delta using percentile on |x|. Runs outside compile graph."""
        if self._python_inited:
            return
        with torch.no_grad():
            new_delta = self.init_quantization_scale(x)
            self.delta.copy_(new_delta.contiguous())
            self.inv_delta.copy_(
                torch.where(
                    self.delta == 0, self.delta.new_tensor(1e-9), 1.0 / self.delta
                )
            )
            self.inited.fill_(1)
            self._python_inited = True

    def init_quantization_scale(self, x: torch.Tensor):
        """Initializes the scale factor (delta) based on percentiles of absolute values."""
        x_clone = (
            x.clone().detach().abs()
        )
        best_score = 1e10
        best_delta = (
            x_clone.max()
            if x_clone.numel() > 0
            else torch.tensor(1e-9, device=x.device, dtype=x.dtype)
        )

        if x_clone.numel() == 0:
            return torch.tensor(
                1e-9, device=x.device, dtype=x.dtype
            )

        for pct in [0.999, 0.9999, 0.99999]:
            try:
                current_delta = torch.quantile(x_clone.reshape(-1), pct)
            except RuntimeError:
                target_np = x_clone.reshape(-1).cpu().float().numpy()
                if target_np.size == 0:
                    continue
                current_delta = torch.tensor(
                    np.percentile(target_np, pct * 100), device=x.device, dtype=x.dtype
                )

            if current_delta <= 1e-9:
                current_delta = torch.tensor(
                    1e-9, device=x.device, dtype=x.dtype
                )

            x_q = self.quantize_no_ste(x.clone().detach(), current_delta)
            score = lp_loss(
                x.clone().detach(), x_q, p=2, reduction="mean"
            )

            if score < best_score:
                best_score = score
                best_delta = current_delta

        if best_delta <= 1e-9:
            best_delta = torch.tensor(1e-9, device=x.device, dtype=x.dtype)

        return best_delta

    def quantize_no_ste(self, x, delta, inv_delta=None, lut=None):
        """Performs LogSqrt2 quantization (no STE).
        Optimizations:
        - Replace division with multiplication by inv_delta.
        - Use LUT of sqrt(2)^(-level) to avoid per-element pow.
        """
        if inv_delta is None:
            inv_delta = _require_same_device(
                x=x, t=self.inv_delta, name="log_inv_delta"
            )
        if lut is None:
            lut = _require_same_device(x=x, t=self._lut_sqrt2_neg_pow, name="log_lut")
        if self.sanitize_inputs:
            x = _finite_like(x)

        x_abs = torch.abs(x)
        # Smallest positive value representable (avoid log(0))
        min_representable = delta * lut[-1]
        x_clamped_abs = torch.clamp(x_abs, min=min_representable)

        x_ratio = x_clamped_abs * inv_delta + 1e-9
        x_int = torch.round(-2.0 * torch.log2(x_ratio))

        x_levels = torch.clamp(x_int, 0, self.n_levels - 1).to(dtype=torch.long)

        x_float_q_abs = delta * lut[x_levels]

        x_float_q = torch.sign(x) * x_float_q_abs

        x_float_q = torch.where(
            x_abs < min_representable, torch.zeros_like(x_float_q), x_float_q
        )

        return x_float_q
