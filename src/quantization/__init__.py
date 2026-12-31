from .erq.erq_quantization_manager import ErqQuantizationManager
from .quantization_manager import QuantizationManager
from .repq.repq_quantization_manager import RepqQuantizationManager

quantization_manager_dict = {
    "erq": ErqQuantizationManager,
    "repq": RepqQuantizationManager,
}


def get_q_manager(quant_type) -> QuantizationManager:
    manager = quantization_manager_dict.get(quant_type)
    if manager is None:
        raise ValueError(f"Quantization manager for type '{quant_type}' not found.")
    return manager
