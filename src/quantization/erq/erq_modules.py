from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantization.common import BaseQuantModule

from .erq_quantizer import LogSqrt2Quantizer, UniformQuantizer, ste_apply


class _TrainableWeightCacheMixin:
    """Cache detached fake-quant values while retaining identity STE gradients."""

    train_weight_cache_enabled: bool
    _cached_train_qweight: torch.Tensor | None

    def _init_train_weight_cache(self) -> None:
        self.train_weight_cache_enabled = False
        self._cached_train_qweight = None

    def prepare_train_weight_cache(self) -> bool:
        weight = getattr(self, "weight", None)
        if (
            not torch.is_tensor(weight)
            or not bool(getattr(weight, "requires_grad", False))
            or not bool(getattr(self, "use_weight_quant", False))
            or bool(getattr(self, "fast_infer_enabled", False))
        ):
            self.reset_train_weight_cache()
            return False

        with torch.no_grad():
            quantized = self.weight_quantizer(weight).detach()
            cached = self._cached_train_qweight
            if (
                torch.is_tensor(cached)
                and cached.shape == quantized.shape
                and cached.dtype == quantized.dtype
                and cached.device == quantized.device
            ):
                cached.copy_(quantized)
            else:
                self._cached_train_qweight = quantized.clone()
        self.train_weight_cache_enabled = True
        return True

    def refresh_train_weight_cache(self) -> bool:
        if not self.train_weight_cache_enabled:
            return self.prepare_train_weight_cache()
        return self.prepare_train_weight_cache()

    def reset_train_weight_cache(self) -> None:
        self.train_weight_cache_enabled = False
        self._cached_train_qweight = None

    def quantized_weight_for_forward(self) -> torch.Tensor:
        if self.train_weight_cache_enabled:
            cached = self._cached_train_qweight
            if cached is None:
                raise RuntimeError("Trainable weight cache is enabled but has not been prepared.")
            # Reattach cached weights to the identity STE for each microbatch.
            return ste_apply(self.weight, cached)
        return self.weight_quantizer(self.weight)


class QuantConv2d(_TrainableWeightCacheMixin, nn.Conv2d, BaseQuantModule):
    """
    Class to quantize weights of given convolutional layer.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        input_quant_params={},
        weight_quant_params={},
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        input_quant_params_conv = deepcopy(input_quant_params)
        input_quant_params_conv["is_act"] = True
        self.input_quantizer = UniformQuantizer(**input_quant_params_conv)
        self.weight_quantizer = UniformQuantizer(**weight_quant_params)

        self.store_input = None
        self.store_output = None

        self.use_input_quant = False
        self.use_weight_quant = False
        self.fast_infer_enabled = False
        self._cached_qweight = None
        self._cached_bias = None
        self._init_train_weight_cache()

    def __repr__(self):
        s = super().__repr__()
        s = "(" + s + "input_quant={}, weight_quant={})".format(self.use_input_quant, self.use_weight_quant)
        return s

    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant
        self.use_weight_quant = weight_quant
        self.fast_infer_enabled = False
        self._cached_qweight = None
        self._cached_bias = None
        self.reset_train_weight_cache()

    def prepare_fast_infer(self, device=None, offload_fp_weight: bool = False):
        """
        Pre-compute quantized weights for fast inference; optional FP offload happens here (not in forward).
        Call this outside torch.compile.
        """
        target_device = device if device is not None else self.weight.device
        self._cached_qweight = self.weight_quantizer(self.weight.to(target_device)).detach()
        self._cached_bias = self.bias.detach().to(target_device) if self.bias is not None else None
        if offload_fp_weight and self.weight.device.type == "cuda":
            self.weight.data = self.weight.data.cpu()
            if self.bias is not None:
                self.bias.data = self.bias.data.cpu()
        self.fast_infer_enabled = True

    def reset_fast_infer(self, device=None):
        """
        Reset fast inference state and optionally move FP weights back.
        Call this outside torch.compile.
        """
        if device is not None:
            if self.weight.device != device:
                self.weight.data = self.weight.data.to(device)
            if self.bias is not None and self.bias.device != device:
                self.bias.data = self.bias.data.to(device)
        self.fast_infer_enabled = False
        self._cached_qweight = None
        self._cached_bias = None

    def forward(self, x):
        if self.use_input_quant and self.input_quantizer is not None:
            x = self.input_quantizer(x)

        fast = self.use_weight_quant and self.fast_infer_enabled

        if self.use_weight_quant and fast:
            w = self._cached_qweight
            b = self._cached_bias
        elif self.use_weight_quant:
            w = self.quantized_weight_for_forward()
            b = self.bias
        else:
            w = self.weight
            b = self.bias

        x = x.contiguous()
        w = w.contiguous()

        out = F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)

        return out


class QuantLinear(_TrainableWeightCacheMixin, nn.Linear, BaseQuantModule):
    """
    Class to quantize weights of given Linear layer
    """

    def __init__(self, in_features, out_features, input_quant_params={}, weight_quant_params={}):
        super().__init__(in_features, out_features)
        input_quant_params_linear = deepcopy(input_quant_params)
        input_quant_params_linear["is_act"] = True
        self.input_quantizer = UniformQuantizer(**input_quant_params_linear)
        self.weight_quantizer = UniformQuantizer(**weight_quant_params)

        self.use_input_quant = False
        self.use_weight_quant = False

        self.store_input = None
        self.store_output = None
        self.fast_infer_enabled = False
        self._cached_qweight = None
        self._cached_bias = None
        self._init_train_weight_cache()

    def __repr__(self):
        s = super().__repr__()
        s = "(" + s + "input_quant={}, weight_quant={})".format(self.use_input_quant, self.use_weight_quant)
        return s

    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant
        self.use_weight_quant = weight_quant
        self.fast_infer_enabled = False
        self._cached_qweight = None
        self._cached_bias = None
        self.reset_train_weight_cache()

    def prepare_fast_infer(self, device=None, offload_fp_weight: bool = False):
        """
        Pre-compute quantized weights for fast inference; optional FP offload happens here (not in forward).
        Call this outside torch.compile.
        """
        target_device = device if device is not None else self.weight.device
        self._cached_qweight = self.weight_quantizer(self.weight.to(target_device)).detach()
        self._cached_bias = self.bias.detach().to(target_device) if self.bias is not None else None
        if offload_fp_weight and self.weight.device.type == "cuda":
            self.weight.data = self.weight.data.cpu()
            if self.bias is not None:
                self.bias.data = self.bias.data.cpu()
        self.fast_infer_enabled = True

    def reset_fast_infer(self, device=None):
        """
        Reset fast inference state and optionally move FP weights back.
        Call this outside torch.compile.
        """
        if device is not None:
            if self.weight.device != device:
                self.weight.data = self.weight.data.to(device)
            if self.bias is not None and self.bias.device != device:
                self.bias.data = self.bias.data.to(device)
        self.fast_infer_enabled = False
        self._cached_qweight = None
        self._cached_bias = None

    def forward(self, x):
        if self.use_input_quant:
            x = self.input_quantizer(x)
        return self.forward_quantized_input(x)

    def forward_quantized_input(self, x):
        """Run the linear op when ``x`` has already been activation-quantized.

        This lets Q/K/V projections that share one input quantizer perform the
        fake-quant operation once while retaining independent weight qparams.
        """
        fast = self.use_weight_quant and self.fast_infer_enabled

        if self.use_weight_quant and fast:
            w = self._cached_qweight
            b = self._cached_bias
        elif self.use_weight_quant:
            w = self.quantized_weight_for_forward()
            b = self.bias
        else:
            w = self.weight
            b = self.bias

        out = F.linear(x, weight=w, bias=b)

        return out


class QuantMatMul(BaseQuantModule):
    """
    Class to quantize weights of given Linear layer
    """

    def __init__(self, input_quant_params={}):
        super().__init__()

        input_quant_params_matmul = deepcopy(input_quant_params)
        input_quant_params_matmul["is_act"] = True
        if "log_quant" in input_quant_params_matmul:
            input_quant_params_matmul.pop("log_quant")
            self.quantizer_A = LogSqrt2Quantizer(**input_quant_params_matmul)
        else:
            self.quantizer_A = UniformQuantizer(**input_quant_params_matmul)
        self.quantizer_B = UniformQuantizer(**input_quant_params_matmul)

        self.use_input_quant = False

    def __repr__(self):
        s = super().__repr__()
        s = "(" + s + "input_quant={})".format(self.use_input_quant)
        return s

    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant

    def forward(self, A, B):
        if self.use_input_quant:
            A = self.quantizer_A(A)
            B = self.quantizer_B(B)

        out = A @ B
        return out
