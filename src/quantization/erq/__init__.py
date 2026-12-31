from .erq_replace_modules import replace_with_quant_modules_hf
from .erq_modules import QuantConv2d, QuantLinear
from .erq_quantizer import UniformQuantizer, LogSqrt2Quantizer
from .utils import replace_w, replace_w_afterquant_vector_twopart

__all__ = [
    "replace_with_quant_modules_hf",
    "QuantConv2d",
    "QuantLinear",
    "UniformQuantizer",
    "LogSqrt2Quantizer",
    "replace_w",
    "replace_w_afterquant_vector_twopart",
]
