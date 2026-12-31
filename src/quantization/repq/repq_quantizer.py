import torch
import torch.nn as nn
import numpy as np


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


def lp_loss(pred, tgt, p=2.0, reduction="none"):
    """
    loss function measured in L_p Norm
    """
    if reduction == "none":
        return (pred - tgt).abs().pow(p).sum(1).mean()
    else:
        return (pred - tgt).abs().pow(p).mean()


class UniformQuantizerRepq(nn.Module):
    """
    PyTorch Function that can be used for asymmetric quantization (also called uniform affine
    quantization). Quantizes its argument in the forward pass, passes the gradient 'straight
    through' on the backward pass, ignoring the quantization that occurred.
    Based on https://arxiv.org/abs/1806.08342.
    :param n_bits: number of bit for quantization
    :param channel_wise: if True, compute scale and zero_point in each channel
    """

    def __init__(self, n_bits: int = 8, channel_wise: bool = False):
        super(UniformQuantizerRepq, self).__init__()
        assert 2 <= n_bits <= 8, "bitwidth not supported"
        self.n_bits = n_bits
        self.register_buffer("n_levels", torch.tensor(2**self.n_bits), persistent=True)
        self.register_buffer("delta", torch.tensor(1.0), persistent=True)
        self.register_buffer("zero_point", torch.tensor(0.0), persistent=True)
        self.register_buffer("inited", torch.zeros(1).bool())
        self.register_buffer("_channel_wise", torch.tensor(channel_wise, dtype=torch.bool))
        self.channel_wise = channel_wise

    def __repr__(self):
        s = super(UniformQuantizerRepq, self).__repr__()
        s = f"({s} inited={self.inited.item()}, channel_wise={self.channel_wise}, n_bits={self.n_bits})"
        return s

    @property
    def channel_wise(self):
        return self._channel_wise.item()

    @channel_wise.setter
    def channel_wise(self, value):
        self._channel_wise = torch.tensor(value, dtype=torch.bool, device=self.n_levels.device)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        def _load_buffer(name, default):
            key = f"{prefix}{name}"
            if key in state_dict:
                buf = state_dict[key]
                if hasattr(self, name):
                    delattr(self, name)
                self.register_buffer(name, buf)
                return True
            else:
                if hasattr(self, name):
                    delattr(self, name)
                self.register_buffer(name, default)
                return False

        inited_flag = True
        inited_flag &= _load_buffer("delta", torch.tensor(1.0, device=self.n_levels.device))
        inited_flag &= _load_buffer("zero_point", torch.tensor(0.0, device=self.n_levels.device))

        inited_key = f"{prefix}inited"
        if inited_key in state_dict:
            inited_val = state_dict[inited_key]
            if hasattr(self, "inited"):
                delattr(self, "inited")
            self.register_buffer("inited", inited_val.clone())
        else:
            if hasattr(self, "inited"):
                delattr(self, "inited")
            self.register_buffer("inited", torch.zeros(1, device=self.n_levels.device).bool())
            inited_flag = False

        if f"{prefix}_channel_wise" in state_dict:
            self.channel_wise = state_dict[f"{prefix}_channel_wise"].item()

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
            self.inited.fill_(False)

    def forward(self, x: torch.Tensor):
        if not self.inited:
            self.delta, self.zero_point = self.init_quantization_scale(x, self.channel_wise)
            self.inited.data = torch.tensor(True)
        if self.delta.device != x.device or self.zero_point.device != x.device:
            self.delta = self.delta.to(x.device)
            self.zero_point = self.zero_point.to(x.device)
        x_int = torch.round(x / self.delta) + self.zero_point
        x_quant = torch.clamp(x_int, 0, self.n_levels - 1)
        x_dequant = (x_quant - self.zero_point) * self.delta
        x_dequant = ste_apply(x, x_dequant)
        return x_dequant

    def init_quantization_scale(self, x: torch.Tensor, channel_wise: bool = False):
        delta, zero_point = None, None
        if channel_wise:
            x_clone = x.clone().detach()
            n_channels = x_clone.shape[-1] if len(x.shape) == 3 else x_clone.shape[0]
            if len(x.shape) == 4:
                x_max = x_clone.abs().max(dim=-1)[0].max(dim=-1)[0].max(dim=-1)[0]
            elif len(x.shape) == 2:
                x_max = x_clone.abs().max(dim=-1)[0]
            elif len(x.shape) == 3:
                x_max = x_clone.abs().max(dim=0)[0].max(dim=0)[0]
            else:
                raise NotImplementedError

            delta = x_max.clone()
            zero_point = x_max.clone()
            for c in range(n_channels):
                if len(x.shape) == 3:
                    delta[c], zero_point[c] = self.init_quantization_scale(x_clone[:, :, c], channel_wise=False)
                else:
                    delta[c], zero_point[c] = self.init_quantization_scale(x_clone[c], channel_wise=False)
            if len(x.shape) == 4:
                delta = delta.view(-1, 1, 1, 1)
                zero_point = zero_point.view(-1, 1, 1, 1)
            elif len(x.shape) == 2:
                delta = delta.view(-1, 1)
                zero_point = zero_point.view(-1, 1)
            elif len(x.shape) == 3:
                delta = delta.view(1, 1, -1)
                zero_point = zero_point.view(1, 1, -1)
            else:
                raise NotImplementedError
        else:
            x_clone = x.clone().detach()
            best_score = 1e10
            for pct in [0.99, 0.995, 0.999, 0.9995, 0.9999, 1.0]:
                try:
                    new_max = torch.quantile(x_clone.reshape(-1), pct)
                    new_min = torch.quantile(x_clone.reshape(-1), 1.0 - pct)
                except:
                    new_max = torch.tensor(
                        np.percentile(x_clone.reshape(-1).cpu(), pct * 100), device=x_clone.device, dtype=torch.float32
                    )
                    new_min = torch.tensor(
                        np.percentile(x_clone.reshape(-1).cpu(), (1 - pct) * 100),
                        device=x_clone.device,
                        dtype=torch.float32,
                    )
                x_q = self.quantize(x_clone, new_max, new_min)
                score = lp_loss(x_clone, x_q, p=2, reduction="all")
                if score < best_score:
                    best_score = score
                    delta = (new_max - new_min) / (2**self.n_bits - 1)
                    zero_point = (-new_min / delta).round()
                elif score.isnan():
                    delta = 1.0
                    zero_point = new_min

        return delta, zero_point

    def quantize(self, x, max, min):
        delta = (max - min) / (2**self.n_bits - 1)
        zero_point = (-min / delta).round()
        x_int = torch.round(x / delta)
        x_quant = torch.clamp(x_int + zero_point, 0, self.n_levels - 1)
        x_float_q = (x_quant - zero_point) * delta
        return x_float_q


class LogSqrt2QuantizerRepq(nn.Module):
    """
    PyTorch Function that can be used for asymmetric quantization (also called uniform affine
    quantization). Quantizes its argument in the forward pass, passes the gradient 'straight
    through' on the backward pass, ignoring the quantization that occurred.
    Based on https://arxiv.org/abs/1806.08342.
    :param n_bits: number of bit for quantization
    :param channel_wise: if True, compute scale and zero_point in each channel
    """

    def __init__(self, n_bits: int = 8, channel_wise: bool = False):
        super(LogSqrt2QuantizerRepq, self).__init__()
        assert 2 <= n_bits <= 8, "bitwidth not supported"
        self.n_bits = n_bits
        self.channel_wise = channel_wise
        self.register_buffer("n_levels", torch.tensor(2**self.n_bits), persistent=True)
        self.register_buffer("delta", torch.tensor(1e-9), persistent=True)
        self.register_buffer("inited", torch.zeros(1).bool())

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        inited = state_dict.get(f"{prefix}inited", False)
        inited = state_dict.get(f"{prefix}inited", False)
        if inited is not None:
            self.inited = inited.clone().detach() if isinstance(inited, torch.Tensor) else torch.tensor(inited)
        else:
            self.inited.data = torch.tensor(False)
        delta = state_dict.get(f"{prefix}delta", None)
        if delta is not None:
            if delta.shape != self.delta.shape:
                del self.delta
                self.register_buffer("delta", delta.clone().detach())
            else:
                self.delta.copy_(delta)

        n_levels = state_dict.get(f"{prefix}n_levels", None)
        if n_levels is not None:
            self.n_levels = n_levels
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            True,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def __repr__(self):
        s = super(LogSqrt2QuantizerRepq, self).__repr__()
        s = f"({s} inited={self.inited.item()}, channel_wise={self.channel_wise}, n_bits={self.n_bits})"
        return s

    def forward(self, x: torch.Tensor):
        if not self.inited:
            self.delta = self.init_quantization_scale(x)
            self.inited.data = torch.tensor(True)

        if self.delta.device != x.device:
            self.delta = self.delta.to(x.device)

        x_dequant = self.quantize(x, self.delta)
        x_dequant = ste_apply(x, x_dequant)
        return x_dequant

    def init_quantization_scale(self, x: torch.Tensor):
        delta = None
        x_clone = x.clone().detach()
        delta = x_clone.max()
        best_score = 1e10
        for pct in [0.99, 0.995, 0.999, 0.9995, 0.9999, 1.0]:
            try:
                new_delta = torch.quantile(x_clone.reshape(-1), pct)
            except:
                new_delta = torch.tensor(
                    np.percentile(x_clone.reshape(-1).cpu(), pct * 100), device=x_clone.device, dtype=torch.float32
                )
            x_q = self.quantize(x_clone, new_delta)
            score = lp_loss(x_clone, x_q, p=2, reduction="all")
            if score < best_score:
                best_score = score
                delta = new_delta

        return delta

    def quantize(self, x, delta):
        from math import sqrt

        x_int = torch.round(-1 * (x / delta).log2() * 2)
        mask = x_int >= self.n_levels
        x_quant = torch.clamp(x_int, 0, self.n_levels - 1)
        odd_mask = (x_quant % 2) * (sqrt(2) - 1) + 1
        x_float_q = 2 ** (-1 * torch.ceil(x_quant / 2)) * odd_mask * delta
        x_float_q[mask] = 0

        return x_float_q
