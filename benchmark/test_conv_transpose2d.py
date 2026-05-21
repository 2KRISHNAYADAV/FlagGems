import torch
import torch.nn.functional as F

from benchmark.attri_util import BenchLevel
from benchmark.performance_utils import GenericBenchmark


def conv_transpose2d_input_fn(shape, dtype, device):
    n, in_c, h, w, out_c, kh, kw, stride, padding, output_padding, groups = shape
    inp = torch.randn((n, in_c, h, w), device=device, dtype=dtype)
    weight = torch.randn((in_c, out_c // groups, kh, kw), device=device, dtype=dtype)
    bias = torch.randn((out_c,), device=device, dtype=dtype)
    return inp, weight, bias, stride, padding, output_padding, groups


@GenericBenchmark(
    input_fn=conv_transpose2d_input_fn,
    op_name="conv_transpose2d",
    torch_op=F.conv_transpose2d,
    dtypes=[torch.float32, torch.float16],
    input_shapes=[
        (1, 1, 8, 8, 1, 3, 3, 1, 1, 0, 1),
        (1, 2, 16, 16, 4, 3, 3, 1, 1, 0, 1),
        (2, 3, 32, 32, 8, 3, 3, 2, 1, 1, 1),
        (1, 4, 16, 16, 4, 3, 3, 1, 1, 0, 2),
    ],
    bench_level=BenchLevel.COMPREHENSIVE,
)
def test_conv_transpose2d(inp, weight, bias, stride, padding, output_padding, groups):
    return F.conv_transpose2d(
        inp,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        groups=groups,
        dilation=1,
    )
