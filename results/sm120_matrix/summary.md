# SM120 Attention Benchmark Summary

- Cases: 36/36 successful
- PackedAttention geometric mean speedup vs PAT: 1.08x
- PackedAttention geometric mean speedup vs vLLM FA2: 2.49x
- PackedAttention wins vs PAT: 36/36
- PackedAttention wins vs vLLM FA2: 34/36
- Maximum absolute error, PackedAttention vs PAT: 0
- Maximum absolute error, vLLM FA2 vs PAT: 0.000488281
- Best/worst PackedAttention speedup vs PAT: 1.30x (`prefix_tokens_1024`) / 1.00x (`candidate_sequences_4`)
- Best/worst PackedAttention speedup vs vLLM FA2: 4.76x (`candidate_sequences_64`) / 0.31x (`batch_size_1`)

## Sweep Summary

| Sweep | Cases | vs PAT | vs FA2 |
| --- | ---: | ---: | ---: |
| batch_size | 6 | 1.07x | 1.56x |
| branching_levels | 3 | 1.08x | 3.72x |
| candidate_sequences | 5 | 1.03x | 3.79x |
| dtype | 2 | 1.13x | 2.55x |
| gqa_ratio | 4 | 1.09x | 2.65x |
| head_dim | 2 | 1.14x | 2.66x |
| prefix_tokens | 5 | 1.11x | 2.70x |
| sharing_ratio | 5 | 1.09x | 1.90x |
| suffix_tokens | 4 | 1.09x | 2.53x |

## Cases

| Case | Sweep | Value | Share | PAT p50 | Packed p50 | FA2 p50 | vs PAT | vs FA2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch_size_1 | batch_size | 1 | 0.0% | 118.40 | 118.11 | 36.27 | 1.00x | 0.31x |
| batch_size_4 | batch_size | 4 | 88.9% | 120.22 | 118.18 | 99.71 | 1.02x | 0.84x |
| batch_size_8 | batch_size | 8 | 88.9% | 153.18 | 134.46 | 189.47 | 1.14x | 1.41x |
| batch_size_16 | batch_size | 16 | 88.9% | 179.62 | 160.94 | 404.42 | 1.12x | 2.51x |
| batch_size_32 | batch_size | 32 | 88.9% | 255.30 | 237.18 | 808.32 | 1.08x | 3.41x |
| batch_size_64 | batch_size | 64 | 88.9% | 365.95 | 347.94 | 1608.22 | 1.05x | 4.62x |
| prefix_tokens_1024 | prefix_tokens | 1024 | 66.7% | 89.44 | 68.99 | 142.69 | 1.30x | 2.07x |
| prefix_tokens_4096 | prefix_tokens | 4096 | 88.9% | 179.52 | 157.09 | 398.30 | 1.14x | 2.54x |
| prefix_tokens_8192 | prefix_tokens | 8192 | 94.1% | 304.48 | 288.13 | 761.55 | 1.06x | 2.64x |
| prefix_tokens_16384 | prefix_tokens | 16384 | 97.0% | 533.86 | 515.47 | 1611.60 | 1.04x | 3.13x |
| prefix_tokens_32768 | prefix_tokens | 32768 | 98.5% | 994.59 | 973.57 | 3228.50 | 1.02x | 3.32x |
| candidate_sequences_4 | candidate_sequences | 4 | 88.9% | 699.74 | 698.16 | 1648.96 | 1.00x | 2.36x |
| candidate_sequences_8 | candidate_sequences | 8 | 88.9% | 523.65 | 509.84 | 1630.88 | 1.03x | 3.20x |
| candidate_sequences_16 | candidate_sequences | 16 | 88.9% | 374.18 | 359.78 | 1644.54 | 1.04x | 4.57x |
| candidate_sequences_32 | candidate_sequences | 32 | 88.9% | 365.98 | 349.47 | 1660.56 | 1.05x | 4.75x |
| candidate_sequences_64 | candidate_sequences | 64 | 88.9% | 365.89 | 349.02 | 1661.23 | 1.05x | 4.76x |
| branching_levels_1 | branching_levels | 1 | 88.9% | 255.33 | 236.83 | 810.34 | 1.08x | 3.42x |
| branching_levels_2 | branching_levels | 2 | 88.9% | 200.08 | 183.68 | 808.74 | 1.09x | 4.40x |
| branching_levels_4 | branching_levels | 4 | 88.9% | 253.33 | 236.94 | 810.72 | 1.07x | 3.42x |
| suffix_tokens_16 | suffix_tokens | 16 | 99.6% | 122.21 | 120.48 | 360.56 | 1.01x | 2.99x |
| suffix_tokens_128 | suffix_tokens | 128 | 97.0% | 138.62 | 128.74 | 363.46 | 1.08x | 2.82x |
| suffix_tokens_512 | suffix_tokens | 512 | 88.9% | 179.46 | 159.15 | 405.12 | 1.13x | 2.55x |
| suffix_tokens_2048 | suffix_tokens | 2048 | 66.7% | 351.58 | 307.01 | 584.58 | 1.15x | 1.90x |
| gqa_ratio_1 | gqa_ratio | 1 | 88.9% | 418.94 | 411.65 | 1649.46 | 1.02x | 4.01x |
| gqa_ratio_2 | gqa_ratio | 2 | 88.9% | 255.30 | 234.91 | 809.92 | 1.09x | 3.45x |
| gqa_ratio_4 | gqa_ratio | 4 | 88.9% | 177.57 | 159.07 | 403.23 | 1.12x | 2.53x |
| gqa_ratio_8 | gqa_ratio | 8 | 88.9% | 153.25 | 134.53 | 189.41 | 1.14x | 1.41x |
| dtype_fp16 | dtype | fp16 | 88.9% | 179.34 | 159.10 | 403.17 | 1.13x | 2.53x |
| dtype_bf16 | dtype | bf16 | 88.9% | 177.54 | 157.06 | 403.23 | 1.13x | 2.57x |
| head_dim_64 | head_dim | 64 | 88.9% | 89.44 | 77.54 | 210.27 | 1.15x | 2.71x |
| head_dim_128 | head_dim | 128 | 88.9% | 175.49 | 154.99 | 404.42 | 1.13x | 2.61x |
| sharing_ratio_0.00 | sharing_ratio | 0.0 | 0.0% | 503.39 | 499.82 | 513.39 | 1.01x | 1.03x |
| sharing_ratio_0.50 | sharing_ratio | 0.5 | 50.0% | 330.91 | 279.94 | 460.51 | 1.18x | 1.65x |
| sharing_ratio_0.75 | sharing_ratio | 0.75 | 75.0% | 239.01 | 216.50 | 431.09 | 1.10x | 1.99x |
| sharing_ratio_0.90 | sharing_ratio | 0.9 | 89.9% | 177.54 | 157.04 | 396.99 | 1.13x | 2.53x |
| sharing_ratio_0.99 | sharing_ratio | 0.99 | 99.0% | 138.34 | 134.56 | 395.98 | 1.03x | 2.94x |
