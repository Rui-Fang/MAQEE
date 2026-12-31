from torch import nn


class BaseQuantModule(nn.Module):
    """
    Base abstract class for all quantized modules.
    """

    def __init__(self):
        super(BaseQuantModule, self).__init__()

    def set_quant_state(self, input_quant=False, weight_quant=False):
        raise NotImplementedError("set_quant_state method not implemented.")

    def forward(self, *input):
        raise NotImplementedError("forward method not implemented.")


class MatMul(nn.Module):
    def forward(self, A, B):
        return A @ B
