[FlagGems Operator Development Competition] Add conv_transpose2d operator

## Summary
Adds a Triton implementation for torch.nn.functional.conv_transpose2d.

## Implementation
- Adds src/flag_gems/ops/conv_transpose2d.py
- Supports NCHW input
- Supports bias
- Supports stride, padding, output_padding, dilation
- Supports groups
- Accumulates in fp32 and stores to output dtype

## Test Coverage
- float32 and float16
- small and medium NCHW shapes
- stride 1 and stride 2
- padding and output_padding
- grouped case
- bias case
- registration smoke test through flag_gems.use_gems()

## Benchmark
Adds benchmark/test_conv_transpose2d.py.

## Notes
This is a correctness-first implementation for the FlagGems operator development competition.
