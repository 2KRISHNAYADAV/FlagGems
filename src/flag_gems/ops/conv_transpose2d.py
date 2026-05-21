import torch
import triton
import triton.language as tl


def _pair(x):
    if isinstance(x, (tuple, list)):
        if len(x) != 2:
            raise RuntimeError("expected int or sequence of length 2")
        return (int(x[0]), int(x[1]))
    return (int(x), int(x))


def conv_transpose2d_output_size(
    input_size,
    kernel_size,
    stride,
    padding,
    output_padding,
    dilation,
):
    return (
        (input_size - 1) * stride
        - 2 * padding
        + dilation * (kernel_size - 1)
        + output_padding
        + 1
    )


@triton.jit
def conv_transpose2d_forward_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    total_elements: tl.constexpr,
    N: tl.constexpr,
    IC: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OC: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_W: tl.constexpr,
    PAD_H: tl.constexpr,
    PAD_W: tl.constexpr,
    DIL_H: tl.constexpr,
    DIL_W: tl.constexpr,
    GROUPS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total_elements

    ow = offsets % OW
    tmp = offsets // OW
    oh = tmp % OH
    tmp = tmp // OH
    oc = tmp % OC
    n = tmp // OC

    ic_per_group: tl.constexpr = IC // GROUPS
    oc_per_group: tl.constexpr = OC // GROUPS

    group_id = oc // oc_per_group
    oc_in_group = oc - group_id * oc_per_group

    acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for ic_rel in tl.static_range(0, ic_per_group):
        ic = group_id * ic_per_group + ic_rel

        for kh in tl.static_range(0, KH):
            ih_num = oh + PAD_H - kh * DIL_H
            valid_h = (ih_num >= 0) & ((ih_num % STRIDE_H) == 0)
            ih = ih_num // STRIDE_H
            valid_h = valid_h & (ih >= 0) & (ih < IH)

            for kw in tl.static_range(0, KW):
                iw_num = ow + PAD_W - kw * DIL_W
                valid_w = (iw_num >= 0) & ((iw_num % STRIDE_W) == 0)
                iw = iw_num // STRIDE_W
                valid_w = valid_w & (iw >= 0) & (iw < IW)

                valid = mask & valid_h & valid_w

                input_offset = ((n * IC + ic) * IH + ih) * IW + iw
                weight_offset = ((ic * oc_per_group + oc_in_group) * KH + kh) * KW + kw

                x = tl.load(input_ptr + input_offset, mask=valid, other=0.0).to(tl.float32)
                w = tl.load(weight_ptr + weight_offset, mask=valid, other=0.0).to(tl.float32)

                acc += x * w

    if HAS_BIAS:
        b = tl.load(bias_ptr + oc, mask=mask, other=0.0).to(tl.float32)
        acc += b

    tl.store(out_ptr + offsets, acc, mask=mask)


def conv_transpose2d(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
):
    stride_h, stride_w = _pair(stride)
    pad_h, pad_w = _pair(padding)
    out_pad_h, out_pad_w = _pair(output_padding)
    dil_h, dil_w = _pair(dilation)

    if input.dim() != 4:
        raise RuntimeError("conv_transpose2d input must be 4D NCHW")

    if weight.dim() != 4:
        raise RuntimeError("conv_transpose2d weight must be 4D")

    if groups <= 0:
        raise RuntimeError("groups must be positive")

    input = input.contiguous()
    weight = weight.contiguous()

    if bias is not None:
        bias = bias.contiguous()

    n, in_channels, in_h, in_w = input.shape
    weight_in_channels, out_channels_per_group, kernel_h, kernel_w = weight.shape

    if weight_in_channels != in_channels:
        raise RuntimeError("weight input channels must match input channels")

    if in_channels % groups != 0:
        raise RuntimeError("input channels must be divisible by groups")

    out_channels = out_channels_per_group * groups

    if bias is not None and bias.numel() != out_channels:
        raise RuntimeError("bias shape must match output channels")

    out_h = conv_transpose2d_output_size(
        in_h,
        kernel_h,
        stride_h,
        pad_h,
        out_pad_h,
        dil_h,
    )
    out_w = conv_transpose2d_output_size(
        in_w,
        kernel_w,
        stride_w,
        pad_w,
        out_pad_w,
        dil_w,
    )

    out = torch.empty(
        (n, out_channels, out_h, out_w),
        device=input.device,
        dtype=input.dtype,
    )

    total = out.numel()
    block = 128
    bias_arg = bias if bias is not None else input
    grid = (triton.cdiv(total, block),)

    conv_transpose2d_forward_kernel[grid](
        input,
        weight,
        bias_arg,
        out,
        total,
        n,
        in_channels,
        in_h,
        in_w,
        out_channels,
        out_h,
        out_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dil_h,
        dil_w,
        groups,
        bias is not None,
        BLOCK=block,
    )

    return out
