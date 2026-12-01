# LuftFit

**Before downloading a model, can I tell whether it fits and how much context I can use?**

LuftFit estimates inference memory from model metadata and the runtime's
allocation rules. The current studies cover specific MLX-LM and native Ollama MLX
paths on Apple silicon.

[Contributions](#contributions) · [Measured studies](#measured-studies) · [Other estimators](#comparison-with-other-estimators) · [Public comparisons](#forecasts-vs-reported-usage) · [Outcome](#outcome) · [Try it](#try-it)

## Where the usual formula falls short

For one full-attention request, the usual estimate is weights plus KV storage.

```math
M_{\mathrm{resident}} \approx W + 2 T L H_{\mathrm{KV}} d_h b_{\mathrm{KV}}
```

$W$ is weight bytes, $T$ is cached tokens, $L$ is layers, $H_{\mathrm{KV}}$ is KV heads per layer, $d_h$ is head width, and $b_{\mathrm{KV}}$ is bytes per KV value. During inference, memory also includes activations, other temporary buffers,
and runtime overhead.

```math
M_{\mathrm{total}}(t) = M_{\mathrm{weights}}(t) + M_{\mathrm{KV}}(t)
  + M_{\mathrm{activations}}(t) + M_{\mathrm{overhead}}(t)
```

Even with Omni's hybrid cache layout accounted for, **3.69 GiB** suggested a fit
at **4 GiB**. The measured MLX peak reached **4.60 GiB** during prefill.

## LFM3 Omni context sweep

At **128,000 total tokens**, weights plus KV predicted **3.69 GiB**. LuftFit's
buffer replay predicted **4.36 GiB**, and MLX measured **4.60 GiB** at peak.
The Ollama runner itself reached **5.91 GiB** of process footprint.

We froze the estimates before running the sweep on one 24 GiB Apple M5.
Each row used a fresh Ollama 0.40.19 native MLX runner, the same NVFP4 checkpoint
with BF16 KV, and 512 output tokens within the listed context.

| Total context | Weights + KV | LuftFit replay | Measured MLX active peak | Runner footprint peak |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 2.41 GiB | 3.02 GiB | 3.14 GiB | 3.51 GiB |
| 49,152 | 2.78 GiB | 3.36 GiB | 3.50 GiB | 4.13 GiB |
| 65,536 | 2.97 GiB | 3.58 GiB | 3.73 GiB | 4.58 GiB |
| 128,000 | 3.69 GiB | 4.36 GiB | 4.60 GiB | 5.91 GiB |

**LuftFit predicted the prefill peak more accurately than weights plus KV at
all four tested context lengths.** Median absolute error fell from **20.4% to
4.0%**, and false fits fell from **6 to 1** across 19 decidable comparisons
against hypothetical active-memory budgets. The remaining false fit was at
128,000 tokens with a 4.50 GiB budget. That request completed on the test Mac
with zero swap-ins or swap-outs. Prefill took 326 seconds. [Study, frozen estimates, and phase measurements](results/omni/report.md).

## Contributions

- **Forecast peak memory before download.** Replay KV growth and Metal buffer
  lifetimes from checkpoint metadata. [128K Omni sweep](results/omni/report.md).
- **Derive allocation schedules from traces.** The replay matched allocation
  order and sizes in 25 of 40 held-out workloads across ten Ollama architectures
  using synthetic checkpoints.
  [Cache-aware replay study](results/architecture-sweep/boundary-study/report.md).
- **Search settings under a memory budget.** Shortlist from metadata and verify
  locally. The optimizer found fits on both held-out workloads after profiling 10 of 36
  candidates. [Optimizer audit](results/optimizer/report.md).

## Measured studies

The studies below ran locally. Each row links the setup, comparison, and limits.

| Study | Result |
| --- | --- |
| [Hybrid MLX-LM prefill](docs/studies.md#hybrid-prefill) | Counting attention scores ruled out four more over-budget comparisons. Selected-chunk probes cut median peak error from 54.2% to 9.5% on two more workloads, with two false exclusions. |
| [Dense MLX-LM replay](docs/studies.md#dense-mlx-lm-replay) | Modeling KV release per forward cut median prefill peak error from 52.3% to 22.3% and raised decode peak error from 3.2% to 28.0% on SmolLM2 and synthetic Llama and Qwen3. |
| [Native Metal buffer reuse](docs/studies.md#native-metal-buffer-reuse) | Across nine Omni, SmolLM2, and synthetic Qwen3 and Llama trials, median prefill peak error fell from 14.4% to 2.5%. Underestimates over 1% rose from one to three. |
| [SmolLM2 decode cache](docs/studies.md#smollm2-decode-cache) | Clearing reusable buffers after 12,288 prefill tokens cut decode footprint p95 from 1,078 to 641 MiB. Both policies had already reached about 1.1 GiB. |
| [SmolLM2 4-bit weights](docs/studies.md#weight-quantization) | Under illustrative peak and p95 limits, the largest passing prompt rose from 2,050 to 6,146 tokens on the test grid. The BF16 forecast minus weight savings gave the same limit. |
| [Quantized KV](docs/studies.md#quantized-kv) | Five synthetic MLX-LM cases matched predicted cache capacity, conversion sizes, and largest attention-score tensors. |
| [Synthetic Qwen2-MoE](docs/studies.md#moe-routing) | Routing four experts instead of two raised process peaks by 21–47 MiB at fixed weight and KV sizes. Replay had 5.3% median peak error on eight cases. |
| [First-response range pilots](docs/studies.md#first-response-range-pilots) | The ranges covered the slowest run in **6/6** Qwen2-MoE cases, **1/2** Gemma-style hybrid cases, **8/8** dense retests, and **1/3** separate dense cases. |
| [Runner footprint](docs/studies.md#runner-footprint-and-initialization) | On SmolLM2, active-plus-reusable replay had 0.9% median error against sampled allocator memory and 4.5% against process peak, with two false fits. |

![SmolLM2 runner footprint exceeds 1 GiB at 4,096 tokens while the allocator forecast still comes in below the budget](results/validation/smollm2-budget.png)

### Cache-aware replay across ten Ollama architectures

Replay selects a schedule by how much of the KV cache the prompt fills. A
lighter observer marks the end of prefill. We calibrated ten synthetic decoders
individually and measured 40 held-out workloads in three cold runs each on
native Ollama MLX on Apple M5.

| Method | Forecasts issued | Median absolute peak error | Worst absolute peak error | False fits |
| --- | ---: | ---: | ---: | ---: |
| Cache-aware allocation replay | **25/40** | **0.0064%** | **0.162%** | **0/200** |
| Same-cache peak interpolation, same 25 workloads | 25/40 | 0.029% | 0.919% | 0/200 |
| Same-cache peak interpolation, all workloads | 40/40 | 0.430% | 2.705% | 0/320 |

All 25 forecasts matched allocation order and sizes, including all ten
architectures at **1,537 input tokens**. Fit checks use hypothetical active
prefill budgets. [Full study and reproduction commands](results/architecture-sweep/boundary-study/report.md).

![Cache-aware forecast and measured active prefill peak at 1,537 tokens across ten Ollama architectures](results/architecture-sweep/boundary-study/1537-token-prefill.png)

### Inference configuration knobs

| Configuration axis | Optimization opportunity |
| --- | --- |
| Weight precision | Reduce resident memory |
| KV precision | Reduce context-dependent memory |
| Prefill chunk size | Reduce temporary activation peaks |
| Context length | Control cache growth |
| Output reserve | Account for future decode growth |
| Cache-clear policy | Reduce sustained footprint |
| Concurrent requests | Balance throughput and memory |

LuftFit generates combinations from these settings, filters them by workload
requirements, and shortlists candidates from metadata before loading weights.
Optional local verification measures peak memory, decode p95, first response,
and throughput for the shortlist. [Optimizer and held-out results](results/optimizer/report.md).

On two held-out workloads, the optimizer found settings that fit after
profiling **10 of 36 candidates**. A separate full sweep showed that those
shortlists recovered **6 of 15** configurations on the measured Pareto frontier.

#### Measured SmolLM2 sweep

On Apple M5, we tested ten SmolLM2 configurations with MLX-LM, three cold runs
each. The default was a 6,144-token prompt, 128 output tokens, and one request.
We selected the configurations in advance. Memory columns show the highest
readings and first response shows the median.

| Setting | Tested change | Process peak (MiB) | Decode p95 (MiB) | First response (ms) |
| --- | --- | ---: | ---: | ---: |
| Weight precision | BF16 → 4-bit weights | 937.0 → **750.6** | 704.2 → **536.8** | 373 → 376 |
| KV precision | Floating-point → 4-bit KV, single-request path | 925.4 → 983.9 | 502.5 → 413.2 | 286 → 797 |
| Prefill chunk size | 2,048 → 512 tokens | 1,032.4 → 815.8 | 726.2 → 713.2 | 379 → 433 |
| Context length | 6,144 → 3,072 prompt tokens | 937.0 → 786.5 | 704.2 → 557.4 | 373 → 160 |
| Output reserve | 128 → 64 output tokens | 937.0 → 937.1 | 704.2 → 703.8 | 373 → 373 |
| Cache-clear policy | Clear reusable buffers after prefill, at 512-token chunks | 815.8 → 815.6 | 713.2 → 504.2 | 433 → 433 |
| Concurrent requests | 1 → 2 requests at 3,072 prompt tokens each | 786.5 → 1,096.4 | 557.4 → 729.7 | 160 → 276 |

For the original workload, only the 4-bit weight variant met both budgets
of **768 MiB peak** and **640 MiB decode p95**. [Full results and frozen estimates](results/configurations/report.md) · [Compare your own configurations](docs/usage.md#compare-configurations-against-a-working-memory-budget).

## Comparison with other estimators

On Gemma 4 12B at 128K, LuftFit's retrospective prefill estimate was
**0.82 GiB above the published peak**. llmfit's GPU budget for the same model
and context was **55.08** in its `minimum.vram_gb` field.

| Workload | Other estimator | LuftFit | Observed |
| --- | --- | --- | --- |
| Gemma 4 12B · 128K · 4-bit MLX | llmfit 1.1.22 · 55.08 minimum GPU budget | **16.52 GiB** active prefill estimate | **15.70 GiB** active peak |
| LFM3 Omni · 128,000 · NVFP4 | Ollama MLX preflight patch · 11.68 GiB scheduler reservation | **4.36 GiB** active prefill estimate | **4.60 GiB** active peak |
| Granite 4.2 8B · 8K · Q6_K llama.cpp | GPUStack v0.29.0 · **8,234 MiB** estimated VRAM | 8,162 MiB file-size-plus-KV baseline | **8,244 MiB** VRAM |
| Granite 4.2 8B · 16K · Q6_K llama.cpp | GPUStack v0.29.0 · **9,538 MiB** estimated VRAM | 9,442 MiB file-size-plus-KV baseline | **9,532 MiB** VRAM |

Ollama's reservation includes 8 GiB for possible prefix snapshots. GPUStack
came closer on both llama.cpp cases under the tested Flash Attention
assumption. [Settings, estimator versions, and sources](docs/studies.md#comparisons-with-other-estimators).

LM Studio's MLX vision context planner uses a one-token probe on the loaded
model. The oMLX prefill guard uses model geometry and current memory usage
at request admission. LuftFit's native Ollama replay can estimate prefill
peaks from the model config and tensor sizes before loading weights.
[LM Studio planner](https://github.com/lmstudio-ai/mlx-engine/blob/main/mlx_engine/model_kit/batched_vision/context_fit.py) · [oMLX guard](https://github.com/jundot/omlx/blob/main/omlx/memory_monitor.py).

## Forecasts vs. reported usage

These public oMLX runs used 4-bit weights. The baseline counts weights and KV
plus fixed state where applicable. The reported values are MLX active peaks,
in GiB. A dash means the study produced only a resident-memory estimate.

| Model and context | Weights + KV baseline | LuftFit prefill scenario | Reported MLX active peak |
| --- | ---: | ---: | ---: |
| Gemma 4 12B · 32K | 7.05 | 9.02 | [9.40](https://omlx.ai/benchmarks/performance/sqoqp2iy) |
| Gemma 4 12B · 64K | 7.55 | 11.52 | [11.60](https://omlx.ai/benchmarks/performance/aaosiuep) |
| Gemma 4 12B · 128K | 8.55 | 16.52 | [15.70](https://omlx.ai/benchmarks/performance/on5b0zoi) |
| Gemma 4 31B · 128K · M5 Pro | 26.86 | 26.86 (fused) | [29.25](https://omlx.ai/benchmarks/performance/s8vswa0h) |
| Gemma 4 31B · 128K · M1 Max | 26.86 | 42.72 (release-era) | [37.40](https://omlx.ai/benchmarks/performance/4selbtyy) |
| Granite 4.2 8B · 1K | 4.76 | 4.72 | [5.26](https://omlx.ai/benchmarks/performance/2dxo82wm) |
| Qwen3.8 27B · 128K | 22.24 | — | [24.75](https://omlx.ai/benchmarks/performance/7ujupd93) |
| Qwen3.6 35B-A3B · 128K | 20.73 | — | [23.63](https://omlx.ai/benchmarks/performance/f26weu0s) |

For Gemma 4 12B at 128K, accounting for materialized attention scores in the
release-era kernel reduced the gap from **7.15 GiB low** to **0.82 GiB high**.
That comparison is retrospective. The older 31B report uses a different
4-bit build from the forecast. The Granite baseline includes KV for the modeled
output reserve, while its prefill scenario stops before decode. The reported
Granite run uses different workload settings. [Saved values and assumptions](results/validation/public-comparison.json) · [More public comparisons](docs/studies.md#public-report-comparisons) · [Comparisons with other estimators](docs/studies.md#comparisons-with-other-estimators).

## Granite 4.2 8B case study

Checkpoint headers and runtime rules let us forecast this case without downloading
weights. With 4-bit MLX weights and 4-bit KV, the modeled **128K prefill peak**
fell from **25.94 GiB** at 2,048-token chunks to **14.20 GiB** at 512. Matching
128K MLX measurements remain open. [Forecast and public measurements](results/granite/report.md).

![Modeled Granite MLX prefill memory from 1K to 128K for BF16 and 4-bit KV at different chunk sizes](results/granite/prefill.png)

<details>
<summary>Public llama.cpp comparison on a 12 GiB RTX 3080 Ti</summary>

With Q6_K weights and FP16 KV, GGUF file size plus KV was within 1% of reported
device memory at 8K and 16K configured context. At 32K the baseline was
11.72 GiB, and llama.cpp ran out of memory. The report allocated each context and
generated a short answer. [Atomic Chat measurements](https://atomic.chat/blog/guides/best-local-llm-12gb).

![Granite GGUF-plus-KV estimates and reported VRAM at 8K and 16K, with an out-of-memory result at 32K](results/granite/reported-vram.png)

</details>

## Outcome

### Established on the tested workloads

- The earlier Qwen3 replay counted 552 MiB of buffer storage. The Metal trace
  recorded 418 MiB of buffers bound at the same time. Tracking when tensors
  shared a buffer brought the forecast closer in seven of nine native Ollama
  comparisons. [Metal study](docs/studies.md#native-metal-buffer-reuse).
- In both rounds, SmolLM2 stayed under a 1 GiB runner budget at 3,072 total tokens
  and exceeded it at 4,096. The allocator replay predicted a fit at 4,096.
  Adding a fixed allowance based on Omni ruled out both context lengths.
  [Footprint study](docs/studies.md#runner-footprint-and-initialization).
- After a short warm-up, SmolLM2 used about 37 MiB more memory outside the MLX
  counters before the next prompt. Changing the tokenizer added 5 to 13 MiB to
  the runner peak with the same weights and MLX peaks.
  [Tokenizer study](docs/studies.md#runner-footprint-and-initialization).

### Verdict

Use the runtime replay to spot likely prefill bottlenecks and narrow down
context, chunk size, and quantization options. For rough planning with native
Ollama MLX, allow **1–2 GiB of optional headroom** above the active-memory
estimate. A measured runner peak for the same workload is better evidence
when the budget is tight.

## Try it

Replay the 128,000-token Omni forecast using the saved config and tensor size.
The 127,488-token prompt leaves room for 512 output tokens. This command runs
without model weights or a GPU.

```bash
uv run --no-project --python 3.12 --with-editable . \
  python -m luftfit.ollama_command_buffers --config results/omni/config.json \
  --weight-bytes 2373215432 --prompt 127488 --linear-storage nvfp4
```

See the [usage guide](docs/usage.md) for quantized KV, profiling a local checkpoint,
the synthetic prefill benchmark, and the tests.

Use the [configuration comparison](docs/usage.md#compare-configurations-against-a-working-memory-budget)
to compare inference settings from metadata and verify budget fits on local MLX checkpoints.
Use the [optimizer](docs/usage.md#search-inference-settings-before-profiling) to generate and shortlist combinations before profiling.
