# Native Ollama prefill across ten architectures

One trace compiler ran against ten distinct text decoder architectures on Apple
M5 with Ollama 0.40.19 and MLX 0.32.5. All ten ran both held-out workloads.
The compiler issued 10 of 20 forecasts, spanning seven architectures. All
ten forecasts encountered a different large-allocation sequence in their
diagnostic traces. This experiment did not establish reliable cross-architecture
peak prediction.

## Method

We generated one small, seeded checkpoint per architecture. The fixtures have
four layers, BF16 model weights apart from specific FP32 recurrent and router
parameters, and an 8,192-entry vocabulary. The selection covers dense attention,
sliding attention, short convolutions, gated delta recurrence, a state-space
model, latent attention, and sparse experts. Six initial and six interleaved
calibration lengths per architecture produced 120 traces. The requests are cold,
single-sequence text prefills in one runner chunk with a 4,096-token context
and one output token.

The same compiler handles all traces. It checks whether the two calibration
lengths bracketing the target use the same ordered large allocation sites. It
infers constant, proportional, quadratic, or affine size rules when at least
three calibration traces share that sequence. It replays each observed release
order and adds the largest measured residual for small allocations to the
upper replay estimate. It takes the fixture's starting allocation from the
calibration traces. The archive includes checkpoint metadata for identifying each
fixture. Forecasts need per-fixture calibration and were tested at new prompt
lengths for those fixtures.

We froze the forecasts and eight hypothetical budgets before collecting three
uninstrumented trials at each target. The score uses the largest printed MLX
active prefill peak across those trials. A separate diagnostic trace checks
allocation and kernel sequences. A comparison baseline linearly interpolates
the peaks from the same two bracketing calibration runs.

## Held-out peaks

All values are MiB of MLX active memory. Delta is forecast minus the maximum
of the three ordinary runs. A dash indicates that the two bracketing traces
used different allocation sequences.

| Architecture | 1,025 forecast | 1,025 measured | Δ | 1,537 forecast | 1,537 measured | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohere2 MoE | — | 88.51 | — | 131.20 | 127.84 | +3.36 |
| Gemma 4 | — | 93.30 | — | — | 134.75 | — |
| GLM-4 MoE Lite | — | 119.67 | — | 158.13 | 182.92 | −24.79 |
| Laguna | — | 91.16 | — | — | 132.36 | — |
| LFM3 | — | 77.10 | — | — | 106.61 | — |
| Llama | 71.52 | 67.02 | +4.50 | 94.02 | 87.52 | +6.50 |
| Nemotron H | 49.91 | 48.78 | +1.13 | 66.94 | 65.31 | +1.63 |
| Qwen3 | 71.53 | 67.02 | +4.51 | 94.03 | 87.52 | +6.51 |
| Qwen3.5 | — | 77.61 | — | 103.32 | 103.22 | +0.10 |
| Qwen3.5 MoE | — | 99.85 | — | 90.10 | 138.54 | −48.44 |

| Method | Cases | Median absolute error | False fits | False exclusions | Budget comparisons |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trace replay, upper of observed schedules | 10 | 6.72% | 4 | 1 | 80 |
| Peak interpolation, same ten cases | 10 | 7.43% | 6 | 0 | 80 |
| Peak interpolation, all cases | 20 | 8.77% | 14 | 0 | 160 |

The ten abstentions leave 80 budget comparisons undecided. Each budget applies
to active prefill allocation. The test does not measure process footprint,
paging, or real out-of-memory behavior. The replay's largest underestimate
was 35.0%. The 1,537-token Qwen3.5 MoE case accounted for three false fits.

## Where the replay broke

The held-out requests have first forwards of 1,024 and 1,536 queries. Both
are exact multiples of the native KV cache's 256-token growth step. The
immediately adjacent calibration lengths are halfway between those steps.
Every covered diagnostic case had four to eight fewer large allocations
than its two neighbors, except Nemotron H, which lost two at each length.
The Llama cases dropped from 49 to 41 and the BF16 copy kernels changed.
The result exposes a weakness in selecting a schedule by bracketing prompt
length. Cache capacity and whether a write fills that capacity are inputs
to that decision. [Ollama KV cache implementation](https://raw.githubusercontent.com/ollama/ollama/v0.40.19/mlxrunner/cache/kvcache.go).

We then alternated three pairs of ordinary and instrumented runs at 1,537
tokens for two missed MoE workloads and a Llama control.

| Architecture | Ordinary peak range (MiB) | Instrumented peak range (MiB) |
| --- | ---: | ---: |
| Llama | 87.52–87.52 | 87.52–87.52 |
| GLM-4 MoE Lite | 182.92–182.92 | 115.38–161.99 |
| Qwen3.5 MoE | 135.40–138.54 | 87.53–87.53 |

The observer alters the peak on these MoE workloads. On Qwen3.5 MoE, its
instrumented peak was close to the 90.10 MiB forecast while every ordinary
trial exceeded 135 MiB. The replay alone cannot distinguish missing lifetimes
from changes to allocation overlap caused by instrumentation. Matching
uninstrumented peaks is a separate validation requirement from matching
a traced schedule. The fixtures also leave trained routing, weight
quantization, multi-chunk contexts, other model sizes, and other hardware
untested.

## Archived inputs

[Calibration traces](calibration.json) · [Frozen forecast](frozen.json) ·
[Ordinary runs and diagnostic traces](observations.json) ·
[Comparison](comparison.json) · [Paired observer check](observer-check.json).

To regenerate the archived comparison from the repository root, use Python
3.11 or newer. Rebuilding the frozen forecasts from an isolated copy of the
archive took 0.05 seconds and 27.9 MiB peak RSS, including Python startup.
The replay and scoring output matched the files above byte for byte.

```bash
study=results/architecture-sweep
mkdir -p "$HOME/Dump/Scratch"
work="$(mktemp -d "$HOME/Dump/Scratch/luftfit-sweep-score-XXXXXX")"
python3 "$study/forecast.py" "$study/calibration.json" "$work/frozen.json"
cmp "$work/frozen.json" "$study/frozen.json"
python3 "$study/evaluate.py" "$work/frozen.json" "$study/observations.json" "$work/comparison.json"
cmp "$work/comparison.json" "$study/comparison.json"
```

To collect new data, use the pinned Homebrew binaries checked by the
[Qwen3 observer runner](../qwen3-plan/capture/run_native.py), Apple Silicon,
and the Command Line Tools. Run the stages in order. Each measurement starts
a private local server and uses the synthetic checkpoint in the disposable
model store. Timing and release overlaps can vary across collections.

```bash
study=results/architecture-sweep
mkdir -p "$HOME/Dump/Scratch"
work="$(mktemp -d "$HOME/Dump/Scratch/luftfit-sweep-capture-XXXXXX")"
sh results/qwen3-plan/capture/build.sh "$work/observer"
uv run --no-project --python 3.12 --with mlx==0.32.5 --with mlx-lm==0.32.2 \
  python "$study/build_fixtures.py" "$work/fixtures" \
  llama qwen3 qwen3_5 qwen3_5_moe lfm3 gemma4_text nemotron_h glm4_moe_lite laguna cohere2_moe
python3 "$study/collect.py" "$work/fixtures" "$work/train" train --observer "$work/observer"
python3 "$study/collect.py" "$work/fixtures" "$work/refine" refine --observer "$work/observer"
python3 "$study/forecast.py" "$work/calibration.json" "$work/frozen.json" --capture-dir "$work"
python3 "$study/collect.py" "$work/fixtures" "$work/holdout" holdout --repeats 3
python3 "$study/collect.py" "$work/fixtures" "$work/diagnostic" diagnostic --observer "$work/observer"
python3 "$study/evaluate.py" "$work/frozen.json" "$work/observations.json" "$work/comparison.json" --capture-dir "$work"
python3 "$study/observer_check.py" "$work/fixtures" "$work/observer-check" --observer "$work/observer"
```
