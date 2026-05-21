import pytest
import torch
import torch.nn.functional as F

import flag_gems
from flag_gems.ops.conv_transpose2d import conv_transpose2d


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize(
    "case",
    [
        ((1, 1, 4, 4), (1, 1, 3, 3), 1, 0, 0, 1, 1),
        ((1, 2, 5, 5), (2, 3, 3, 3), 1, 1, 0, 1, 1),
        ((2, 3, 8, 8), (3, 4, 3, 3), 2, 1, 1, 1, 1),
        ((1, 4, 6, 7), (4, 2, 2, 3), (2, 1), (0, 1), (0, 0), 1, 1),
        ((1, 4, 5, 5), (4, 2, 3, 3), 1, 1, 0, 1, 2),
    ],
)
def test_conv_transpose2d_forward(dtype, case):
    input_shape, weight_shape, stride, padding, output_padding, dilation, groups = case

    inp = torch.randn(input_shape, device=flag_gems.device, dtype=dtype)
    weight = torch.randn(weight_shape, device=flag_gems.device, dtype=dtype)

    ref = F.conv_transpose2d(
        inp,
        weight,
        bias=None,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        groups=groups,
        dilation=dilation,
    )

    res = conv_transpose2d(
        inp,
        weight,
        bias=None,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        groups=groups,
        dilation=dilation,
    )

    atol = 1e-2 if dtype == torch.float16 else 1e-4
    rtol = 1e-2 if dtype == torch.float16 else 1e-4

    torch.testing.assert_close(res, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_conv_transpose2d_bias(dtype):
    inp = torch.randn((1, 2, 6, 6), device=flag_gems.device, dtype=dtype)
    weight = torch.randn((2, 3, 3, 3), device=flag_gems.device, dtype=dtype)
    bias = torch.randn((3,), device=flag_gems.device, dtype=dtype)

    ref = F.conv_transpose2d(inp, weight, bias=bias, stride=1, padding=1)
    res = conv_transpose2d(inp, weight, bias=bias, stride=1, padding=1)

    atol = 1e-2 if dtype == torch.float16 else 1e-4
    rtol = 1e-2 if dtype == torch.float16 else 1e-4

    torch.testing.assert_close(res, ref, atol=atol, rtol=rtol)


def test_conv_transpose2d_registration_smoke():
    inp = torch.randn((1, 1, 4, 4), device=flag_gems.device, dtype=torch.float32)
    weight = torch.randn((1, 1, 3, 3), device=flag_gems.device, dtype=torch.float32)

    ref = F.conv_transpose2d(inp, weight, stride=1, padding=1)

    with flag_gems.use_gems():
        res = F.conv_transpose2d(inp, weight, stride=1, padding=1)

    torch.testing.assert_close(res, ref, atol=1e-4, rtol=1e-4)
