from __future__ import annotations

import torch
from torch import nn


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def _inverse_softplus(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp_min(torch.finfo(x.dtype).eps)
    return x + torch.log(-torch.expm1(-x))


class PDQQuantizer(nn.Module):
    """McQueen's parametric differentiable fake quantizer.

    The forward path is quantize-dequantize. Precision, scale (alpha), and
    threshold/step (beta) remain differentiable during search. Precision is a
    scalar per quantizer; alpha and beta preserve ERQ's calibrated tensor shape.
    """

    def __init__(
        self,
        *,
        initial_bits: float,
        initial_step: torch.Tensor | float,
        min_bits: float = 2.0,
        max_bits: float = 8.0,
        signed: bool = True,
        eps: float = 1.0e-8,
    ) -> None:
        super().__init__()
        if not 2.0 <= min_bits <= initial_bits <= max_bits <= 8.0:
            raise ValueError("Expected 2 <= min_bits <= initial_bits <= max_bits <= 8")
        step = torch.as_tensor(initial_step, dtype=torch.float32).detach().abs().clamp_min(eps)
        self.precision = nn.Parameter(torch.tensor(float(initial_bits), dtype=torch.float32))
        self.log_alpha = nn.Parameter(_inverse_softplus(step))
        self.log_beta = nn.Parameter(_inverse_softplus(step.clone()))
        self.min_bits = float(min_bits)
        self.max_bits = float(max_bits)
        self.signed = bool(signed)
        self.eps = float(eps)
        self.hardened = False

    @property
    def effective_precision(self) -> torch.Tensor:
        # The straight-through clamp allows the budget gradient to recover out-of-range bits.
        clamped = self.precision.clamp(self.min_bits, self.max_bits)
        precision = self.precision + (clamped - self.precision).detach()
        return _ste_round(precision) if self.hardened else precision

    @property
    def alpha(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.log_alpha).clamp_min(self.eps)

    @property
    def beta(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.log_beta).clamp_min(self.eps)

    def _reshape_qparam(self, qparam: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if qparam.ndim == 0 or qparam.numel() == 1:
            return qparam
        if qparam.ndim == x.ndim:
            return qparam
        if qparam.ndim == 1 and x.ndim >= 2 and qparam.shape[0] == x.shape[0]:
            return qparam.reshape(qparam.shape[0], *([1] * (x.ndim - 1)))
        return qparam

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        work = x.float()
        precision = self.effective_precision
        if self.signed:
            qmax = _ste_round(torch.pow(2.0, precision - 1.0) - 1.0).clamp_min(1.0)
            qmin = -_ste_round(torch.pow(2.0, precision - 1.0))
        else:
            qmax = _ste_round(torch.pow(2.0, precision) - 1.0).clamp_min(1.0)
            qmin = torch.zeros_like(qmax)

        alpha = self._reshape_qparam(self.alpha, work)
        beta = self._reshape_qparam(self.beta, work)
        integer = _ste_round(work / beta)
        clipped = torch.maximum(torch.minimum(integer, qmax), qmin)
        quantized = alpha * clipped
        return quantized.to(dtype=x.dtype)

    @torch.no_grad()
    def harden(self) -> int:
        bit = int(torch.round(self.effective_precision).clamp(self.min_bits, self.max_bits).item())
        self.precision.fill_(float(bit))
        self.precision.requires_grad_(False)
        self.hardened = True
        return bit

    def extra_repr(self) -> str:
        precision = float(self.effective_precision.detach().cpu())
        return (
            f"precision={precision:.3f}, range=[{self.min_bits:g}, {self.max_bits:g}], "
            f"signed={self.signed}, hardened={self.hardened}"
        )


def _pdq_initial_step(
    quantizer: nn.Module,
    *,
    signed: bool,
    initial_step: torch.Tensor | None = None,
) -> torch.Tensor:
    if initial_step is not None:
        return initial_step.detach().float()

    n_bits = float(quantizer.n_bits)
    delta = getattr(quantizer, "delta", torch.tensor(1.0))
    if not torch.is_tensor(delta):
        delta = torch.tensor(float(delta))
    delta = delta.detach().float().abs()

    # ERQ's logarithmic attention-probability quantizer stores the maximum
    # representable value in delta, not a uniform quantization step.
    if type(quantizer).__name__ == "LogSqrt2Quantizer":
        return delta / max(2.0**n_bits - 1.0, 1.0)

    zero_point = getattr(quantizer, "zero_point", None)
    if torch.is_tensor(zero_point):
        zero_point = zero_point.detach().float()
        minimum = -zero_point * delta
        maximum = (2.0**n_bits - 1.0 - zero_point) * delta
        if signed:
            qmax = max(2.0 ** (n_bits - 1.0) - 1.0, 1.0)
            return torch.maximum(minimum.abs(), maximum.abs()) / qmax
        return maximum.clamp_min(0.0) / max(2.0**n_bits - 1.0, 1.0)
    return delta


def pdq_from_erq(
    quantizer: nn.Module,
    *,
    min_bits: float,
    max_bits: float,
    signed: bool,
    initial_step: torch.Tensor | None = None,
) -> PDQQuantizer:
    n_bits = float(quantizer.n_bits)
    delta = getattr(quantizer, "delta", torch.tensor(1.0))
    if not torch.is_tensor(delta):
        delta = torch.tensor(float(delta))
    step = _pdq_initial_step(quantizer, signed=signed, initial_step=initial_step)
    return PDQQuantizer(
        initial_bits=n_bits,
        initial_step=step,
        min_bits=min_bits,
        max_bits=max_bits,
        signed=signed,
    ).to(device=delta.device)
