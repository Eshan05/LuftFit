# LuftFit usage

Run these commands from the repository root. The metadata-only tools use Python
and model metadata. Commands that evaluate MLX graphs or profile requests
require Apple silicon and the pinned MLX dependencies.

[Back to the README](../README.md) · [Study index](studies.md)

## MLX prefill baseline

The baseline uses a generated BF16 hybrid model with full and sliding-window attention. It compares weights plus KV with a per-chunk estimate that also counts materialized attention scores. Budgets are frozen before measurement. The [report](../results/prefill/report.md), [forecasts](../results/prefill/forecast.json), and [raw profiles](../results/prefill/measurements.json) use the MLX allocator peak through the first generated token.

Across four workloads and 16 budget comparisons, the chunk estimate caught **four additional over-budget cases** with zero false exclusions. It left six of the twelve measured over-budget comparisons undecided.

Run the study on Apple silicon with Python 3.12 and the pinned MLX dependencies. The runner generates the checkpoint locally and writes results to a new directory.

```bash
uv run --no-project --python 3.12 --with-editable '.[mlx]' \
  python -m luftfit.experiment ~/Dump/Scratch/luftfit-prefill/run-1
```

Regenerate the report from the captured artifacts or run the tests.

```bash
uv run --no-project --python 3.12 --with-editable '.[mlx]' \
  python -m luftfit.experiment results/prefill --report-only
uv run --no-project --python 3.12 --with-editable '.[dev,mlx]' python -m pytest -q
```

### Experimental selected-chunk estimate

Use `--selected-chunk` to run two comparison workloads on the same generated fixture.
The probe seeds synthetic KV state for the first chunk, last two full chunks, and
any final partial chunk. It freezes the highest estimated peak before profiling
the complete requests. The report compares peak error and hypothetical budget
exclusions. The estimate can overpredict, so use it for diagnosis.

```bash
uv run --no-project --python 3.12 --with-editable '.[mlx]' \
  python -m luftfit.experiment ~/Dump/Scratch/luftfit-prefill/probe-1 --selected-chunk
```

## Tools

### MLX decoder on Apple silicon

Run a small prefill with randomly initialized weights and synthetic tokens. The demo prints
the logits shape and compares the parameter count and KV-cache tensor bytes with the formulas.

```bash
uv run --no-project --python 3.12 --with-editable '.[mlx]' python -m luftfit.mlx_model
```

The decoder uses MLX tensor operations. It returns one key/value pair per layer,
and its causal attention materializes a score matrix that grows quadratically
with prompt length.

To recommend a batch for a 1 GiB process-memory budget, pass a prompt length and
dtype. The command calibrates against a six-layer MLX fixture with random weights.

```bash
uv run --no-project --python 3.12 --with-editable '.[mlx]' python -m luftfit.mlx_budget --seq 192 --dtype bfloat16
```

The command takes five measurements at the selected dtype, fits the extra cost of input
tokens and attention scores, and adds a margin based on calibration error plus 32 MiB.
It also measures startup in a fresh process that initializes the model and exits before prefill.
Each of the two verification runs reports the MLX allocator peak during prefill
(`prefill_mlx_peaks_mib`) and the macOS whole-process peak (`peaks_mib`). If either whole-process
peak exceeds the budget, the command halves the batch and checks again. A `null` recommendation
means the command found no verified fit. Results apply to this decoder and runtime configuration.

### Profile a local MLX checkpoint

With MLX LM 0.32.2 available in the LuftFit environment, profile a checkpoint
already on disk using synthetic token IDs.

```bash
python -m luftfit.mlx_profile --checkpoint /path/to/checkpoint --prompt 4096 --output 128 --trace
```

Startup measures model loading. Prefill runs through the first generated token
and decode covers the remaining tokens. The profiler reports a time-weighted
p95 from periodic samples, an MLX allocator high-water mark for each phase,
and the OS process footprint. The process high-water mark is cumulative. When
it does not advance during a phase, the phase high-water field is null and
the sampled maximum is available. A phase with only boundary samples has no p95.

Sampling defaults to 10 ms. The report includes the sample count and largest
sample gap for each phase. Two host counter readings bracket each phase.
`host_paging_delta_pages` contains the changes and
`host_paging_average_pages_per_second` reports average swap-in, swap-out,
compression, and decompression rates over `host_paging_interval_seconds`.
The rates and time at warning or critical pressure describe the whole host.
Page-ins can include reading mapped model weights. Compare the swap and
compression rates with an idle baseline and generation speed to investigate
memory contention.

### Compare configurations against a working memory budget

Use a manifest to compare checkpoint variants, prompt length, output reserve,
batch size, prefill step, KV precision, and the optional post-prefill clear.
The [example manifest](../results/configurations/manifest.json) includes all
seven choices. Paths are relative to the manifest. Each variant supplies a
config, stored tensor payload bytes, and the full-precision KV dtype.

```bash
python -m luftfit.mlx_configurations results/configurations/manifest.json \
  --budget-mib 768 --decode-p95-budget-mib 640
```

This command reads metadata without opening weight files or running inference.
It reports weight and cache costs and, where supported, dense BF16 allocator
scenarios. A process-memory fit is unverified at this stage. Quantized weights
and quantized KV can change the execution path, so their component estimates
leave peak prediction open.

To measure, set each variant's optional `checkpoint` field to a local MLX
checkpoint and add `--measure --trials 3`. Use `--freeze` to save the metadata
estimates before profiling. Every trial starts a fresh process. The largest
observed footprint and, when requested, the largest decode p95 must both fit.
Among passing settings for the same workload and precision, the command reports
the fastest first response and the Pareto-optimal tradeoffs in memory, latency,
and decode throughput. Varying the prompt, output, batch, or precision produces
its own group. The profiles use synthetic input tokens.

For a KV precision comparison, set `single_request` on the floating-point
control and `kv_bits` on the quantized case. The quantized case uses stock
MLX-LM single-request generation. Batched cases use equal-length requests
under `BatchGenerator`. [Measured SmolLM2 sweep](../results/configurations/report.md).

### Check operational fit from saved trials

Apply new memory and speed limits to a saved `mlx_configurations --measure`
or `mlx_optimize --verify` report. Optimizer archives can include the measured
complement as well as the shortlist. From the repository root, score the
saved SmolLM2 sweep with a 900 MiB budget, a 300 ms first-response limit, and a
minimum decode speed of 200 tokens/s.

```bash
PYTHONPATH=src python3 -m luftfit.operational_fit results/configurations/measurements.json \
  --budget-mib 900 --max-first-response-seconds 0.3 --min-decode-tokens-per-second 200
```

Every saved trial must generate the requested output and meet all three limits.
The evaluator uses the largest peak process footprint, the slowest first
response, and the lowest decode speed. First-response time begins after
model loading. In a batch it measures the first response in the batch, and
decode throughput is aggregate tokens/s. A case with insufficient evidence,
such as a one-token response with no decode phase, stays unverified.

`longest_passing_contexts` lists the largest **tested** prompt plus output
for each batch size and output length with a passing trial set. For the example
above, `shorter-context` passes at 3,200 total tokens. The 6,272-token
`affine4-weights` case meets the memory limit and misses the response-time limit.
The command reads saved profiles without loading checkpoints.

### Forecast responsiveness before downloading weights

The experimental `mlx_operational_forecast` command accepts a checkpoint
`config.json` and forecasts time to first token and aggregate decode speed
for unquantized BF16 or FP16 dense Llama and Qwen2/3 models. It times synthetic
layers using the same MLX-LM `BatchGenerator` path as the profiler. For deeper
models it measures two and four layers, then extrapolates to the configured
depth. Use calibration from the same chip, macOS version, dtype and runtime.

For example, calibrate on the Qwen3 fixture config at two prompt lengths.
An existing checkpoint file is unnecessary for either command.

```bash
PYTHONPATH=src python3 -m luftfit.mlx_operational_forecast calibrate \
  --config results/optimizer/heldout-qwen3/config.json \
  --prompt 1537 --prompt 6145 --output 64 > calibration.json

PYTHONPATH=src python3 -m luftfit.mlx_operational_forecast forecast \
  --config results/configurations/metadata/bf16.json --calibration calibration.json \
  --prompt 2049 --prompt 4609 --prompt 6657 --output 64 \
  --max-first-response-seconds 0.3 --min-decode-tokens-per-second 200
```

Each range contains the low, central and high estimate. A case meets the
forecast limits when its slowest estimated first token and lowest estimated
decode speed both pass. A range that straddles a limit leaves the decision
uncertain. The report gives the largest forecast passing prompt on the
supplied grid for each chunk size. `--probe-budget-mib` caps the planned size
of the synthetic test.

The timing starts after model loading and assumes the workload completes.
These empirical ranges cover responsiveness under calibration-like conditions.
Cold model load, memory pressure, sustained request scheduling, tail latency
and completion reliability still require separate evidence.

### Time synthetic operators by precision

`mlx_latency_probe` times one hidden-to-intermediate projection and one causal
attention call on MLX. It reads dimensions, floating-point dtype, and the default
native weight quantization from a local `config.json`. The same command accepts
both SmolLM2 configurations below. Install the pinned `mlx` extra first.

```bash
for variant in bf16 affine4; do
  PYTHONPATH=src python3 -m luftfit.mlx_latency_probe \
    "results/configurations/metadata/$variant.json" --query-tokens 512 --key-tokens 2048
done
```

Use `--dtype float16` to change the synthetic floating-point operands or
`--kv-bits 4 --kv-group-size 64` to time stock affine KV attention independently
of the weight format. The probe creates synthetic operands, warms each operator,
and reports individual synchronized timings and their median. These are component
timings for the selected shapes. The projection uses the default weight format
in the config, and the attention call starts with an already prepared KV cache.

Repeat `--shape QUERYxKEY` to time several shapes for the same checkpoint
metadata and precision in one MLX process. The resulting JSON contains a
`probes` list in the order the shapes were supplied.

```bash
PYTHONPATH=src python3 -m luftfit.mlx_latency_probe results/configurations/metadata/affine4.json \
  --shape 512x512 --shape 512x2048 --shape 1x2048
```

### Search inference settings before profiling

Use `mlx_optimize` to generate settings from a search space and plan which
ones to verify. The [example search](../results/optimizer/heldout-smollm2/search.json)
uses checkpoint metadata, permitted choices for each knob, and minimum prompt,
output, and concurrency requirements. Paths are relative to the manifest.

```bash
PYTHONPATH=src python3 -m luftfit.mlx_optimize results/optimizer/heldout-smollm2/search.json \
  --budget-mib 768 --decode-p95-budget-mib 640 --shortlist 5
```

The `search` object accepts arrays for `variant`, `kv_bits`, `prefill_step`,
`prompt`, `output`, `clear_cache_after_prefill`, and `batch`. Omitted axes
use the manifest's defaults. Weight and KV case combinations are checked
against the runtime's supported paths. For each variant you can optionally
supply a `quality` object keyed by `float` or KV bit width. Use a shared
task-specific scale if supplying quality scores across variants. A
`min_quality` requirement admits only combinations with a sufficient score.

The planner compares modeled memory and streaming work across valid
combinations. It prioritizes candidates near or below the memory limits and
uses the remaining verification slots to cover other precisions and tradeoffs.
The memory projections help order the search. Process peak and decode p95
require local verification. The traffic figures are relative work proxies
for first response and decode throughput. Candidates with unknown quality
are compared within their own weight and KV format.

The dense BF16 peak estimator and optimizer use the optional CPU-only C++
replay when the extension is installed. With a C++ compiler available, install
from the checkout and check that the extension imports.

```bash
uv run --no-project --python 3.12 --with-editable . python -c 'from luftfit import _mlx_replay'
```

Run either planner in the same environment. The Python replay runs when the
extension is unavailable or a forecast needs larger integers than the native
replay supports. Both paths use the same schedule and tensor sizes and produce
the same forecast JSON.

Set local `checkpoint` paths and add `--verify --trials 3` to run only the
shortlist. Use `--freeze` to save the selection before starting any measurements.
The verified frontier covers measured budget fits among those candidates.
The [held-out search audit](../results/optimizer/report.md) checks the selection
against the full measured grid.

### Replay reusable KV buffers at the decode boundary

```bash
python -m luftfit.mlx_allocator --config config.json --prompt 12288 --prefill-step 512
```

The replay starts at the last prompt-chunk cache clear for an equal-length
batch with standard full-attention caches. It follows the KV copy into
generation and any capacity growth during the first two one-token forwards.
It reports live, reusable, and released bytes under per-buffer and
whole-cache release schedules. The schedules describe possible orderings.
They omit other model buffers, in-flight allocations later in decode, and
eviction due to allocator pressure.

To measure the same boundary, run the profiler with and without
`--clear-cache-after-prefill`. The `decode_entry` fields report active MLX
memory and the reusable pool before and after the optional clear.

### Estimate dense MLX-LM peaks

```bash
python -m luftfit.mlx_peak --config config.json --weight-bytes 268435456 \
  --prompt 4096 --output 128 --prefill-step 512
```

This metadata-only estimate models cold, equal-length BF16 text batches on
the MLX-LM 0.32.2 Llama and Qwen2/3 dense paths. Supply the bytes of the
tensors the runtime loads. It follows prompt chunks, generation priming,
and decode, and tracks peak MLX active and allocator-managed memory. The
managed estimate includes reusable buffers. The two schedules exercise early
and deferred releases of replaced KV buffers. They are scenarios for
comparison. Whole-process overhead and eviction under memory pressure still
need independent evidence before making a RAM-budget decision.

The optional kernel probe uses synthetic Q, K, V and mask tensors and a limit
on planned probe storage. Pass the saved JSON with `--attention-probes`.
Each measured scratch size applies to its exact query and key lengths and
attention geometry. The replay represents the measured scratch as one
temporary allocation. For unprobed shapes, pass `--attention fused` or
`--attention materialized` when the path is known. The default leaves score
storage out of unprobed shapes.

```bash
python -m luftfit.mlx_peak_probe --config config.json --shape 512 4096 \
  --shape 1 4224 > attention-probes.json
```

### Replay native Ollama MLX prefill allocations

```bash
python -m luftfit.ollama_peak --config config.json --weight-bytes 2373215432 \
  --prompt 32704
```

The experimental replay covers Ollama 0.40.19's native MLX LFM3, Llama and Qwen3
text decoders for one cold request. Pass the loaded weight bytes, including
any tensors the runtime loads for idle modalities. The prompt length includes
the final seed token. The replay uses model dimensions and layer types to size
append-only KV, rotating KV, convolution tails, and BF16 operator tensors. It
reports the weights-plus-cache floor and active-memory estimates for releasing
replaced cache buffers per layer or per chunk. Both schedules can underpredict
due to overlap across operators, kernel workspace, or prefix snapshots. The
output is for diagnosis. Process footprint and RAM-budget decisions require
additional evidence.

For rough planning, leave **1–2 GiB of optional headroom** above the native
Ollama MLX active-memory estimate. In a 128,000-token LFM3 Omni run on a 24 GiB
Apple M5, MLX active memory peaked at 4.60 GiB and the Ollama runner footprint
peaked at 5.91 GiB. When the budget is tight, use a measured process peak for
the same workload if available.

The command-buffer replay adds a CPU-only scheduling experiment for the same
decoders. It counts the distinct bound elements within each Metal command
buffer and tracks when the last command that references a tensor can finish.
For operators that can write into a uniquely owned input, the replay preserves
the physical buffer across both values. A value with another consumer or a
retained cache entry keeps its own lifetime. The models cover eligible RMS
normalization, RoPE, elementwise operations, and fused SwiGLU.
The two scenarios cover immediate completion after submission and completion
delayed until the MLX scheduler throttles its queue. Kernel workspaces, actual
ownership during GPU evaluation, and the dispatch order can differ from the
modeled graph. These scenarios can miss a real peak.

```bash
python -m luftfit.ollama_command_buffers --config config.json \
  --weight-bytes 2373215432 --prompt 12224 --linear-storage nvfp4
```

The defaults follow MLX 0.32.5's base/Pro Metal limits. For a runtime with an
override, pass the matching `--ops-limit` and `--elements-limit-mib`. The latter
uses units of 2²⁰ bound elements, as in the MLX commit counter.
The CLI applies its storage format uniformly to projections. For mixed-format
checkpoints, the Python estimate accepts projection storage overrides.

### Estimate full-attention scores before downloading weights

Pass a model's `config.json` and the runtime's prefill step and score dtype.
For a local MLX workload using native causal attention, `--attention auto`
checks unevaluated chunk graphs in order of score size to find the largest
materialized score. It uses the installed MLX build and GPU and needs only
metadata. The example uses the 131,071 tokens
processed in chunks for a 131,072-token prompt with one token reserved for priming.

```bash
python -m luftfit.mlx_prefill --config config.json --prefill-tokens 131071 \
  --prefill-step 512 --score-dtype bfloat16 --attention auto
```

For a remote runtime, leave attention unspecified to see the conditional score
size. Pass `--attention materialized` or `--attention fused` when the path is
known. An optional `--allocator-budget-bytes` checks only a lower bound on MLX
active allocations. Include `--live-weight-bytes` when those weights are known
to be live during the attention call. A bound above the budget rules out that
configuration. Otherwise the fit is undetermined. The command covers cold,
equal-length full attention. Sliding layers, KV storage, other temporary buffers,
and whole-process footprint require separate accounting.

For a gross capacity check, pass `--total-memory-gib 24` in place of an explicit
allocator budget. On Apple silicon, use the unified memory capacity. The total
memory input changes the capacity comparison while the estimate itself follows
from the workload and the runtime.

### Estimate quantized KV cache storage

Use a model's `config.json` with stock MLX-LM 0.32.2 affine KV quantization.
The estimate needs only Python and model metadata. It models a cold, single
request with standard full-attention KV caches, including the full-attention
layers of hybrid recurrent models.

```bash
python -m luftfit.mlx_kv --config config.json --prompt 131072 --output 128 \
  --kv-bits 4 --kv-group-size 64 --dtype bfloat16
```

The report compares full-attention KV storage with and without quantization.
It counts packed values, scales, biases, reserved rows, and the unquantized
cache before conversion. The conversion occurs after the first forward pass
that reaches `--quantized-kv-start` (5,000 tokens by default). The report
also gives the largest single dense attention score tensor after conversion.
MLX-LM's quantized attention can allocate larger temporary buffers even when
its cache is smaller. These are component estimates. A fit decision still
requires weights, recurrent state where applicable, conversion and growth
temporaries, and allocator and process overhead.

## Layout
- `src/luftfit/experiment.py` runs the MLX prefill study and scores its frozen predictions.
- `src/luftfit/mlx_prefill.py` inspects the local MLX attention graph and estimates the score allocation.
- `src/luftfit/mlx_profile.py` measures memory per phase for an existing checkpoint.
- `src/luftfit/mlx_model.py` and `src/luftfit/spec.py` implement the synthetic decoder and its tensor layout.
