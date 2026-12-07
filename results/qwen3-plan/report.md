# Native Qwen3 allocation plans

We generated a prefill allocation plan from native Ollama and MLX traces.
The plan can be replayed from metadata with no accelerator or loaded weights.
The test used one Apple M5, Ollama 0.40.19, MLX 0.32.5, and random-weight
Qwen3 fixtures imported as NVFP4 with MXFP8 K, V, and down projections.
Each measurement used one cold request, a context of 8,192 tokens, the
default Metal submission limits, and one output token.

## Results

Each forecast was frozen before its holdout ran. We scored the maximum
prefill active-memory peak from three ordinary runs per prompt. Separate
instrumented runs checked the allocation and kernel sequences.

| Holdout geometry (hidden × intermediate) | Forecasts | Peaks matching at reported precision | Largest error, hand-written → generated | False exclusions, hand-written → generated | Unexpected kernel paths |
| --- | ---: | ---: | ---: | ---: | ---: |
| 896 × 2,304 | 8 of 10 | 8 of 8 | 15.83 MiB → <0.005 MiB | 2 → 0 | 1 |
| 1,024 × 2,304 | 10 of 12 | 10 of 10 | 15.93 MiB → <0.005 MiB | 4 → 0 | 0 |

The budget counts use 72 and 90 hypothetical comparisons respectively.
Both estimators made zero false fit calls on the paired workloads. On the
second holdout, the hand-written replay had **0.014%** median absolute error
and every generated estimate matched the log at **0.01 MiB** precision. The
two unsupported workloads per holdout
had a partial chunk of 1,023 or 1,280 queries. The hand-written path produced
a number for both, so the generated plan still has narrower coverage.
[First forecast](holdout-forecast.json) · [Follow-up forecast](followup-forecast.json) ·
[Rebuild both scorecards](../../docs/studies.md#rebuild-derived-results).

The first plan accepted the 2,817-token prompt, whose 768-query tail
switched eight `gg2_copybfloat16bfloat16` dispatches to
`gg3_copybfloat16bfloat16`. The allocation call sites matched and the whole
prefill peak still matched. That case failed the predeclared kernel check.
Additional probes on the calibration geometries showed that pooling the
short-tail traces could assign different requested sizes to the same
allocation position. We split short chunks by the observed cache offset and
query length, then froze a new forecast for the second geometry. All accepted
workloads passed the kernel check on that geometry.

## How the plan is generated

The allocator observer records requested and physical byte sizes and
tracks the lifecycle of each backing buffer. Summing **2,052 allocation
and release events** in the reference run reproduces each active-memory
reading and the exact **442,250,804-byte** prefill high-water mark.
The separate Metal observer records bindings, kernel identities, and
command submission timing. [Anonymized allocator events](allocator-ledger.json).

The compiler aligns allocation call sites in calibration traces and finds
expressions for their requested sizes from model width, feed-forward width,
query count, and cache dimensions. It instantiates the observed release orders
for the requested dimensions and takes the highest resulting peak. Size rules
that produce conflicting physical sizes leave the estimate undecided. The first
and follow-up plans used **72** and **111** calibrated chunks respectively.
[Calibration inputs](calibration.json) · [Follow-up calibration inputs](calibration-followup.json).

On a cold CPU-only invocation, replaying the follow-up forecast at 7,937
tokens took **0.03 s** wall time and **22.3 MiB** peak RSS, including Python
startup. The observation probes can change GPU completion timing. Their
peaks are excluded from accuracy scoring. The native observer is tied to
the captured Homebrew builds and its private allocator ABI. Kernel and shape
coverage on a new runtime or model family requires another test.

## Reproduce the archived analysis

From the repository root, compile both plans and score the frozen forecasts
with Python. The archived inputs contain metadata, counters, and anonymized
allocation records. The scorer checks that the recompiled plan matches the
hash in the frozen forecast. The [full rebuild](../../docs/studies.md#rebuild-derived-results)
also verifies the generated plans and scorecards against their published hashes.

```bash
study=results/qwen3-plan
mkdir -p "$HOME/Dump/Scratch"
work="$(mktemp -d "$HOME/Dump/Scratch/luftfit-qwen3-plan-XXXXXX")"
python3 "$study/fit_plan.py" "$study/calibration.json" --output "$work/plan.json"
python3 "$study/fit_plan.py" "$study/calibration-followup.json" --split-short \
  --output "$work/plan-followup.json"
python3 "$study/score.py" --round 1 --output "$work/comparison.json"
python3 "$study/score.py" --round 2 --output "$work/comparison-followup.json"
```

Run a metadata-only forecast using one of the saved checkpoint layouts.

```bash
python3 results/qwen3-plan/replay_plan.py \
  --plan "$work/plan-followup.json" \
  --metadata results/qwen3-plan/followup-forecast.json --prompt 7937
```

## Collect new native traces

The observer targets the exact Ollama, MLX, and MLX-C binaries checked by
[`run_native.py`](capture/run_native.py). With those builds and Command Line
Tools available, build the observer and generate a synthetic checkpoint in
a disposable directory. The example starts a private local server backed by
that directory. Omitting `--observer-dir` runs a control with tracing off.

```bash
study=results/qwen3-plan
work="$(mktemp -d)"
sh "$study/capture/build.sh" "$work/observer"
uv run --no-project --python 3.12 --with mlx==0.32.5 --with mlx-lm==0.32.2 \
  python "$study/capture/fixtures.py" "$work" base
python3 "$study/capture/run_native.py" "$work/train-base-5000" 5000 \
  --store "$work/base-store" --model luftfit-qwen3-base:latest \
  --observer-dir "$work/observer"
```

To build a plan from new runs, generate the `base`, `width`, and `ffn`
fixtures and collect the prompt lengths named in the calibration inputs.
Give each run a prefix of `train-<fixture>-<prompt>` in that same directory.
Pass the directory to `fit_plan.py` with the same options as above.
New captures can differ in release timing. The archived input files fix the
observed schedules used in the two frozen forecasts.
