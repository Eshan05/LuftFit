# MLX prefill baseline

Apple M5 with MLX 0.32.5 and MLX-LM 0.32.2. The runner generates a BF16 Gemma-style fixture with two full and two sliding-window layers. Each case uses 2 fresh processes and generates 4 tokens per request.

The observed value is the higher MLX active-memory peak through the first generated token. The resident estimate counts weights plus KV at the end of the prompt. The chunk estimate counts live weights, KV rows, and one score tensor at each modeled attention call, then takes the maximum.

| Requests × prompt | Chunk | Weights + KV (MiB) | Chunk estimate (MiB) | Measured peak (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 1 × 8,193 | 512 | 50.5 | 177.5 | 265.0 |
| 1 × 8,193 | 2,048 | 50.5 | 46.5 | 260.1 |
| 2 × 12,289 | 512 | 115.6 | 497.5 | 640.5 |
| 2 × 12,289 | 2,048 | 115.6 | 107.5 | 608.6 |

Across 16 comparison budgets, the chunk estimate correctly ruled out **4** budgets above weights plus KV. **2** were also above the weights-plus-scores estimate. It made **0** false exclusions and left **6 of 12** measured over-budget cases undecided.

The budgets were frozen before profiling and applied to the recorded peaks. The runs had no imposed cap. The chunk estimate ends before generation priming and omits cache padding, overlapping copies, masks, projection buffers, and kernel workspace. Raw profiles include separate macOS process and paging measurements.
