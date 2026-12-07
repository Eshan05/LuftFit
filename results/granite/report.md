# Granite 4.2 8B case study

We froze the forecast before looking up public measurements. It uses checkpoint headers and runtime allocation rules for one cold text request, with 512 output tokens reserved. The MLX chart estimates active prefill memory from weights, KV growth, and a per-layer temporary-buffer scenario. At 128K context, the 4-bit KV scenario drops from **25.94 GiB to 14.20 GiB** when the prefill chunk drops from 2,048 to 512 tokens. Whole-process memory and the full-context peaks still need measurement. [Forecast inputs and results](forecast.json).

![Modeled MLX active prefill memory across 1K–128K context for BF16 and 4-bit KV caches at different chunk sizes](prefill.png)

The RTX 3080 Ti comparison checks the simpler GGUF file size plus KV baseline in llama.cpp. With Q6_K weights and FP16 KV, the estimate was **82 MiB below** reported device memory at 8K configured context and **90 MiB below** at 16K. At 32K, the baseline was 11.72 GiB and the run failed on the 12 GiB card. The report measured device memory after allocating each context and generating a short answer. [Atomic Chat measurements](https://atomic.chat/blog/guides/best-local-llm-12gb).

![Granite Q6_K file-plus-KV estimates and reported VRAM at 8K and 16K, with an out-of-memory result at 32K](reported-vram.png)

On Apple silicon, an M4 Max report measured **8.13 GB of process footprint** with an 8K context filled using IBM's 4-bit MLX checkpoint. That metric includes more than MLX active allocations. A separate M6 oMLX run reported **5.26 GiB of peak active memory** at 1K with a different benchmark setup. These reports leave the 64K and 128K MLX peak forecasts unverified. [M4 Max report](https://unifiedmemory.dev/benchmarks/ep1/models/granite-4.2-8b/), [M6 report](https://omlx.ai/benchmarks/performance/2dxo82wm).

Regenerate both charts from the saved [forecast](forecast.json) and [public readings](reports.json).

```bash
uv run --no-project --with matplotlib==3.10.8 python results/granite/plot.py
```

To recreate the forecast on Apple silicon, use the archived
[checkpoint metadata and tensor headers](metadata/) and the pinned MLX
version. Each checkpoint's metadata records its repository ID, revision, and
verbatim UTF-8 shard headers, including padding. The script reads those headers
locally and checks the attention path with the installed MLX build.

```bash
run_dir="$(mktemp -d)"
uv run --no-project --python 3.12 --with-editable '.[mlx]' \
  python results/granite/reproduce.py "$run_dir/granite-forecast.json"
```
