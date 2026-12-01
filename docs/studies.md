# LuftFit studies

The validation summaries include hashes of their original comparison inputs.
The [input manifest](../results/validation/inputs/manifest.json) maps them to
archived files or to a `json_key` within a study summary. It records the
published hashes for inputs that were sanitized. Run
`python3 results/validation/verify_inputs.py` from the repository root to check
both forms of archived input. The [Omni study](../results/omni/report.md) includes
collection and scoring commands. The [Granite study](../results/granite/report.md)
includes a forecast script that uses archived checkpoint headers.

[README](../README.md) · [Usage guide](usage.md)

The local studies below used an Apple M5. They compare different targets, including
MLX active allocations, active plus reusable allocations, and macOS process
footprint. The budget grids apply hypothetical thresholds to recorded runs.
The machine had spare memory during these experiments.

The linked JSON files contain saved forecasts, measurements, or scored summaries.
Where we extracted fields from larger files, the archive records the source
SHA-256 hashes. The [usage guide](usage.md) covers the packaged experiments
and profilers for collecting new data.

## Rebuild derived results

From the repository root, regenerate the derived scorecards, allocation plans,
Omni summary, and 128K optimizer forecast. The rebuild checks every output
against its [published SHA-256](../results/rebuild.sha256). It uses the saved
measurements and needs no model weights or accelerator.

```bash
mkdir -p "$HOME/Dump/Scratch"
work="$(mktemp -d "$HOME/Dump/Scratch/luftfit-rebuild-XXXXXX")"
uv run --no-project --python 3.12 --with numpy python results/rebuild.py "$work"
```

## LFM3 Omni context sweep

The [local Omni sweep](../results/omni/report.md) covers four cold text requests
at 16,384 to 128,000 total tokens on Ollama 0.40.19 and MLX 0.32.5. Every run
generated 512 output tokens. The replay reduced median prefill active-peak error
from 20.4% to 4.0%. One false fit remained across 19 decidable comparisons.
The 128,000-token request took 326 seconds to prefill and reached 5.91 GiB of
runner footprint.

## Hybrid prefill

The [packaged prefill baseline](../results/prefill/report.md) ran four
workloads on a generated four-layer BF16 fixture with full and sliding-window
attention. A score-aware estimate correctly excluded four more of the 16 budget
comparisons than weights plus KV. It made zero false exclusions and left six
of the twelve measured over-budget cases undecided.

A [selected-chunk probe](../results/validation/selected-chunk.json) then measured
the first, late, and partial prefill chunks with pre-seeded KV. On two new
workloads from the same fixture, median active-peak error fell from 54.2%
to 9.5%. Correct exclusions rose from 7 to 27 across 50 budget comparisons.
The point estimate also made two false exclusions.

## Dense MLX-LM replay

The [dense replay study](../results/validation/dense-replay.json) used
MLX-LM 0.32.2 and MLX 0.32.5. SmolLM2 and synthetic Llama and Qwen3 ran six
BF16 workloads twice with 32 output tokens. Peak error uses the median of each
pair. Fit decisions use the larger observed peak.

| Estimator | Prefill active peak | Decode active peak |
| --- | ---: | ---: |
| Weights plus KV | 52.3% | 3.2% |
| Release replaced KV per layer | 48.0% | 0.9% |
| Release replaced KV at the end of each forward | 22.3% | 28.0% |

Isolated attention probes left the modeled prefill maximum unchanged on these
workloads. The phase results favor different release schedules.

The [score generator](../results/validation/score_dense_replay.py) uses the
archived paired readings and 49 budget thresholds. The scorecard is included in
the [rebuild](#rebuild-derived-results). To print it on its own, run from the
repository root.

```bash
python3 results/validation/score_dense_replay.py
```

## Native Metal buffer reuse

A [Metal binding trace](../results/validation/native-reuse.json) observed
417.67 MiB of concurrently bound storage in a synthetic Qwen3 chunk. The earlier
replay counted 551.65 MiB. The exact allocator high-water mark was 421.76 MiB.
The binding count measures the storage bound by the traced commands.

We compared forecasts with and without backing-buffer reuse on nine measured
workloads spanning Omni, SmolLM2, and synthetic Llama and Qwen3. All used native
Ollama 0.40.19 with MLX 0.32.5. Some runs lowered the command-buffer commit
threshold. Median absolute error of the scheduler-queue scenario improved from
14.4% to 2.5%. Seven estimates got closer. Underestimates greater than 1% rose
from one to three, including synthetic Llama cases.

The [native Qwen3 plan experiment](../results/qwen3-plan/report.md) then
generated allocation schedules from runtime traces. It matched all ten
accepted workloads on a second held-out geometry at the log's display
precision. Two tail shapes remained unsupported.

The [ten-architecture sweep](../results/architecture-sweep/report.md) ran
20 held-out single-chunk workloads, with forecasts for ten. Median absolute
error was 6.72% where it issued a forecast. The largest underestimate was 35.0%,
and paired native runs showed that the observer could lower the measured MoE
peak substantially.

The [cache-boundary follow-up](../results/architecture-sweep/boundary-study/report.md)
tested a lower-overhead observer and a marker that separates prefill from decode.
Cache-aware replay forecast 25 of 40 fresh workloads across all ten architectures.
All 25 matched the diagnostic allocation sites and request sizes. Median absolute
peak error was 0.0064% and same-cache interpolation reached 0.430% across all 40.

## SmolLM2 decode cache

In a [phase-p95 experiment](../results/validation/phase-p95.json), prefill and
decode process p95 had 14.9% and 30.4% median absolute error across six SmolLM2
workloads. Decode MLX active p95 tracked within 0.36% median error while process
p95 was underestimated in every decode case.

A [cache-clear follow-up](../results/validation/decode-transition.json)
isolated the long-context case. At a prompt length of 12,288 tokens,
clearing reusable MLX buffers after prefill changed the median decode process
p95 from 1,078 to 641 MiB. Decode active p95 stayed at 535 MiB. At 12,290
tokens the final prefill chunk already grew the KV buffers, and the default
decode-entry pool was 153 MiB instead of 438 MiB. Both prompts exceed the
checkpoint's configured 8,192 tokens. The workloads test allocator behavior.

## Weight quantization

The [SmolLM2 format comparison](../results/validation/quantized-weights.json)
froze packed-weight, peak, and decode p95 forecasts before exporting the
affine 4-bit checkpoint. Measured weight payloads matched the predicted
269,030,016 BF16 bytes and 75,715,200 4-bit bytes. KV stayed in BF16.

We applied a hypothetical 640 MiB lifetime peak budget and a 512 MiB decode
p95 budget, reserving 128 output tokens. The forecasts and measurements agreed
on the largest passing prompt on the grid for each format. BF16 reached 2,050
tokens and 4-bit reached 6,146. A weight-savings-only baseline reached the same
conclusion with 1.20% median peak error, versus 1.51% for the format-aware
4-bit forecast.

## Quantized KV

The [quantized KV component check](../results/validation/quantized-kv.json)
used five synthetic MLX-LM cases with dense or hybrid layers and group-wise
affine 3-, 4-, or 8-bit KV. Frozen predictions matched measured cache capacity,
packed storage, conversion timing and sizes where conversion occurred, and the
largest explicit score tensor. The checks measure components separately.
Whole-process peaks at long contexts remain open.

## MoE routing

The [MoE experiment](../results/validation/moe.json) used an untrained
12-layer native Qwen2-MoE fixture, with eight routed experts and one shared
expert per layer. Two cold trials per case compared routing two or four
experts per token on the same BF16 weights. The 83.7 MiB all-expert weight
payload and the prefill KV sizes matched the forecasts.

Routing four experts increased peak process footprint by 21–47 MiB.
Measured decode p95 changed by at most 4 MiB. Across eight cases, the prototype
had 5.3% median peak error and 6.7% median decode p95 error. At hypothetical
peak budgets it made five false exclusions and zero false fits. At decode p95
budgets it made six false fits. Trained routing distributions, quantized expert
kernels, and expert offload remain open.

## First-response range pilots

The pilots ran on Apple M5 with MLX-LM 0.32.2 and MLX 0.32.5. First-response
time starts after model loading. A traffic-only baseline overpredicted one
SmolLM2 first response by more than 2× after calibration on Qwen3. We then
timed one- and two-layer synthetic fixtures and extrapolated to the target
depth. For the six-layer Gemma-style fixture, we timed one and two complete
blocks of alternating sliding-window and full-attention layers.

On the same eight archived dense cases, successive range methods covered
**0/8**, **5/8**, and **8/8** slowest runs. The final method kept the cold
timing projection as its upper bound. We applied that range rule to a
separate dense archive, the 12-layer Qwen2-MoE fixture, and the Gemma-style
fixture. The dense and MoE comparisons used archived timings. The hybrid
forecasts were frozen before three new cold runs per case.

| Test set | Model | Prompt tokens | Prefill chunk | Predicted range (ms) | Slowest measured (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Dense retest | SmolLM2 | 5,377 | 512 | 211.6–512.5 | 362.0 |
| Dense retest | SmolLM2 | 5,377 | 1,024 | 160.7–389.3 | 318.5 |
| Dense retest | SmolLM2 | 5,377 | 2,048 | 129.4–313.2 | 306.1 |
| Dense retest | SmolLM2 | 3,072 | 1,024 | 81.9–198.3 | 161.3 |
| Dense retest | SmolLM2 | 6,144 | 1,024 | 176.8–428.2 | 373.5 |
| Dense retest | Synthetic Qwen3 | 3,472 | 512 | 25.7–62.3 | 57.4 |
| Dense retest | Synthetic Qwen3 | 3,472 | 1,024 | 27.6–66.7 | 38.6 |
| Dense retest | Synthetic Qwen3 | 3,472 | 2,048 | 23.5–56.9 | 36.9 |
| Separate dense cases | Synthetic Llama | 3,072 | 512 | 156.5–379.0 | **124.9** |
| Separate dense cases | Synthetic Qwen3 | 6,145 | 2,048 | 70.5–170.7 | **186.1** |
| Separate dense cases | SmolLM2 | 6,145 | 512 | 242.6–587.5 | 510.2 |
| MoE | Qwen2-MoE, 2 experts per token | 1,026 | 512 | 25.7–62.2 | 41.3 |
| MoE | Qwen2-MoE, 4 experts per token | 1,026 | 512 | 21.5–52.0 | 42.5 |
| MoE | Qwen2-MoE, 2 experts per token | 4,098 | 512 | 79.7–193.1 | 105.4 |
| MoE | Qwen2-MoE, 4 experts per token | 4,098 | 512 | 87.6–212.1 | 110.1 |
| MoE | Qwen2-MoE, 2 experts per token | 8,066 | 512 | 237.4–574.9 | 250.1 |
| MoE | Qwen2-MoE, 4 experts per token | 8,066 | 512 | 176.2–426.7 | 247.8 |
| Hybrid | Gemma-style fixture | 3,073 | 512 | 38.2–92.5 | 88.8 |
| Hybrid | Gemma-style fixture | 6,145 | 2,048 | 122.7–297.1 | **300.2** |

Bold measurements fell outside the predicted range. Qwen2-MoE covered
**all 6 cases**, with 32 correct deadline calls and 10 undecided. The separate
dense archive covered **1 of 3**. Its Qwen3 forecast would have incorrectly
passed a 180 ms deadline. The hybrid covered **1 of 2**, with the longer
prompt narrowly missing a 300 ms deadline.

## Runner footprint and initialization

At Omni's 32K paired footprint peak, the sampler found 3,323 MiB active in MLX,
567 MiB in reusable buffers, and a 167 MiB difference between their sum and the
runner footprint. The [footprint study](../results/validation/process-footprint.json)
then froze estimates for seven SmolLM2 contexts. The experimental active-plus-reusable
replay had 0.9% median error against the matching sampled allocator metric.
Against the runner peak it had 4.5% error, with two false fits across 42 budget
comparisons. Applying Omni's 152 MiB loaded-state allowance raised median error
to 9.2%, removed both false fits, and added two false exclusions.

On the 1 GiB grid, two 3,072-token runs peaked near 1,002 MiB. Two 4,096-token
runs peaked near 1,041 MiB. [Footprint chart](../results/validation/smollm2-budget.png).

Regenerate the chart from the saved footprint comparisons.

```bash
uv run --no-project --with matplotlib==3.10.8 python results/validation/plot.py
```

In a separate [tokenizer study](../results/validation/tokenizer.json), keeping
weights and prompt token IDs fixed while expanding the test vocabulary added 5 MiB
to the runner peak without merge rules and 12–13 MiB with them. A four-output-token
warm-up raised the pre-request footprint outside MLX's counters by about 37 MiB.
A separate check adapted the release tokenizer to the Ollama parser and verified
that the adaptation preserved its token IDs on both prompts. The raw file-size
predictor overestimated its prefill residual by 10–12 MiB. Compact JSON size
reduced the errors to 2–4 MiB.

## Comparisons with other estimators

LuftFit's retrospective Gemma 4 12B estimates were closer to the published
oMLX peaks at 32K, 64K, and 128K than llmfit's catalog budgets. The largest
LuftFit error was **0.82 GiB**. With `mlx-4bit` weights and FP16 KV, llmfit
1.1.22 returned **19.08**, **31.08**, and **55.08** in its `minimum.vram_gb`
field. Its 128K plan assigns 48 GiB to KV alone. The LuftFit scenario assumes
the release-era attention kernel and 2,048-token chunks. llmfit reports a
minimum GPU budget, while oMLX measures active memory.
[Gemma measurements](https://omlx.ai/benchmarks/performance/on5b0zoi) · [llmfit planner](https://github.com/AlexsJones/llmfit/blob/v1.1.22/llmfit-core/src/plan.rs).

For the same Omni checkpoint at 128,000 tokens, a published Ollama MLX
preflight patch gives **11.68 GiB** of scheduler reservation, including
**8 GiB** for prefix snapshots. LuftFit estimates **4.36 GiB** of active
prefill memory against **4.60 GiB** measured.
[Ollama patch](https://github.com/ollama/ollama/commit/3aab6ed161ecf88ecc3fa41b16101968423bfb08) · [Omni measurements](../results/omni/report.md).

On Granite Q6_K with llama.cpp, GPUStack's GGUF estimator v0.29.0 came within
**10 MiB** of the reported VRAM at both 8K and 16K. Our file-size-plus-KV baseline
was **82 and 90 MiB low**. The GPUStack run assumed Flash Attention and default
batch sizes because the public benchmark leaves those flags unspecified.
[GPUStack GGUF estimator](https://github.com/gpustack/gguf-parser-go/tree/v0.29.0) · [Granite measurements](https://atomic.chat/blog/guides/best-local-llm-12gb).

[Archived outputs and reproduction commands](../results/validation/inputs/peer-comparison/README.md).

## Public report comparisons

These use checkpoint metadata and published measurements. The public reports
sometimes leave details such as checkpoint revision, KV format, or effective
chunk size open. The [README comparison](../README.md#forecasts-vs-reported-usage)
shows the resident baseline, the modeled prefill scenario where available, and
the active peak together. [Saved values and assumptions](../results/validation/public-comparison.json).

| Case | Comparison |
| --- | --- |
| [Granite 4.2 8B](../results/granite/report.md) | Metadata forecasts cover 1K–128K. The 128K MLX peaks await validation. Matching GGUF weights-plus-KV is within 1% of reported VRAM for two llama.cpp context allocations, and the third allocation failed. |
| Gemma 4 12B | At 128K, a weights-plus-KV floor of 8.55 GiB was below a 15.70 GiB published active peak. A retrospective release-era model with materialized scores estimated 16.52 GiB. [128K report](https://omlx.ai/benchmarks/performance/on5b0zoi). |
| Gemma 4 31B | At 128K, the frozen fused-attention floor was 26.86 GiB. Published active peaks were 29.25 GiB on M5 Pro and 36.25 GiB on M5 Ultra with different oMLX versions. [M5 Pro](https://omlx.ai/benchmarks/performance/s8vswa0h) · [M5 Ultra](https://omlx.ai/benchmarks/performance/6326o0gl). |
| Llama 3.1 8B and Qwen3 | Frozen floors were 4.71 GiB at 4K for Llama 3.1 8B, 12.74 GiB at 32K for Qwen3 14B, and 19.00 GiB at 32K for Qwen3 30B-A3B. Reported active peaks were 5.41, 13.27, and 19.70 GiB respectively. [Llama](https://omlx.ai/benchmarks/performance/qopa208d) · [Qwen3 14B](https://omlx.ai/benchmarks/performance/3wfgadhf) · [Qwen3 MoE](https://omlx.ai/benchmarks/performance/b44rmgc1). |
| Qwen hybrid models | At 128K the metadata floors were 22.24 GiB for Qwen3.8 27B and 20.73 GiB for Qwen3.6 35B-A3B. Reported active peaks were 24.75 and 23.63 GiB, with separate process readings of 30.96 and 25.03 GiB. [27B](https://omlx.ai/benchmarks/performance/7ujupd93) · [35B-A3B](https://omlx.ai/benchmarks/performance/f26weu0s). |
