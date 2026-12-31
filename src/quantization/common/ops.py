import torch
import torch.nn.functional as functional
from torch.nn.modules.utils import _pair


def conv2d_im2col(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """
    Generalised im2col‑based Conv2d that supports grouped / depth‑wise conv.

    input : (N, Cin,  H,  W)
    weight: (Cout, Cin/groups, kH, kW)
    """
    stride = _pair(stride)
    padding = _pair(padding)
    dilation = _pair(dilation)

    n, cin, h, w = input.shape
    cout, cpg, kh, kw = weight.shape
    assert cin == cpg * groups, "Cin incompatible with groups"

    # (N, Cin*kH*kW, L)   where L = Hout*Wout
    cols = functional.unfold(input, kernel_size=(kh, kw), dilation=dilation, padding=padding, stride=stride)
    n_l = cols.shape[-1]

    # -> (N, groups, Cpg*kH*kW, L) -> (N, groups, L, Cpg*kH*kW)
    cols = cols.view(n, groups, cpg * kh * kw, n_l).transpose(2, 3)

    # weight: (groups, Cout_pg, Cpg*kH*kW) -> (groups, Cpg*kH*kW, Cout_pg)
    cout_pg = cout // groups
    weight = weight.view(groups, cout_pg, cpg * kh * kw).permute(0, 2, 1)

    out = torch.matmul(cols, weight)

    if bias is not None:
        bias = bias.view(groups, cout_pg)
        out = out + bias

    hout = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    wout = (w + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    out = out.permute(0, 1, 3, 2).reshape(n, cout, hout, wout)
    return out


def im2col(input_data, kernel_size, stride, padding):
    input_padded = functional.pad(input_data, (padding, padding, padding, padding))
    batch_size, channels, height, width = input_padded.shape
    out_height = (height - kernel_size) // stride + 1
    out_width = (width - kernel_size) // stride + 1
    cols = torch.zeros(batch_size, channels, kernel_size, kernel_size, out_height, out_width, device=input_data.device)

    for y in range(kernel_size):
        y_max = y + stride * out_height
        for x in range(kernel_size):
            x_max = x + stride * out_width
            cols[:, :, y, x, :, :] = input_padded[:, :, y:y_max:stride, x:x_max:stride]

    cols = cols.permute(0, 4, 5, 1, 2, 3).reshape(batch_size * out_height * out_width, -1)
    return cols
