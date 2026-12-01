# Lightweight tracing and cache-aware replay

The [first ten-architecture sweep](../report.md) found that tracing depressed
the apparent prefill peak on two MoE workloads. It also found that neighboring
prompt lengths could use different allocation sequences. We tested the
observer separately, then compared allocation replay on fresh native Ollama
runs using both a shared cache-state rule and a prefill boundary marker.

## Observer experiment

On the original Llama, GLM-4 MoE Lite, and Qwen3.5 MoE fixtures, we rotated
five measurement modes through five runs per mode at 1,537 input tokens.
The buffered modes record events in a bounded memory mapping. The full mode
includes Metal tracing and uses the original allocator stack walks and
synchronous writes. The allocator-only mode drops Metal tracing. A second
comparison tests a buffered single return address in place of a stack walk.
A third comparison adds a marker at the cache clear after the Ollama prefill
log. Each paired comparison has five ordinary and five instrumented runs per
fixture.

| Observer comparison | Llama | GLM-4 MoE Lite | Qwen3.5 MoE |
| --- | ---: | ---: | ---: |
| Ordinary, five-mode comparison | 87.52 | 182.92 | 128.63–138.54 |
| Full original trace | 87.52 | 112.34–138.74 | 72.26–87.53 |
| Original allocator-only trace | 87.52 | 125.98–182.92 | 116.37–117.13 |
| Buffered, no call sites | 87.52 | 182.92 | 135.39–138.54 |
| Buffered, stack walks | 87.52 | 119.76–182.92 | 85.88–117.13 |
| Ordinary, direct-caller comparison | 87.52 | 182.92 | 131.64–138.54 |
| Buffered, direct caller | 87.52 | 182.92 | 135.39–138.54 |
| Ordinary, boundary comparison | 87.52 | 182.92 | 134.64–138.54 |
| Buffered, direct caller and boundary | 87.52 | 182.92 | 128.64–138.54 |

Values are ranges of active prefill peaks in MiB, with an exact value shown
when every printed peak agreed. The lighter modes recovered the ordinary
maximum in all three controls. The marked variant still changed the low end
of the observed Qwen3.5 MoE range. Metal tracing and stack walks both affect
this comparison, so we score forecasts against ordinary runs with every hook
disabled. [Five-mode runs](observer-modes.json) ·
[Direct-caller comparison](observer-caller.json) ·
[Boundary comparison](observer-boundary.json).

## Cache-aware replay

Ollama 0.40.19 rounds the capacity of a newly created full-attention KV
cache up to a 256-token block. These cold, single-chunk fixtures all use at
least one such cache. We consider the number of unused slots at the end of
the write when selecting training traces. We require bracketing calibration
traces in the same padding state with the same allocation-site sequence,
and at least three traces in that group. The same size inference and release
replay apply across the ten architectures. In addition to prompt length, size
rules can use allocated capacity and the product of query length and capacity.
[Ollama KV cache implementation](https://raw.githubusercontent.com/ollama/ollama/v0.40.19/mlxrunner/cache/kvcache.go).

The first retry used the direct-caller observer, the millisecond log window,
and fresh checkpoints with a 4,096-entry vocabulary and 1,280 dense
intermediate width. Replay issued forecasts for **9 of 40** held-out
workloads across seven architectures. Median absolute error was **0.015%**
on those cases, with zero false fits across 72 hypothetical budgets. A
nearest-prompt schedule selector on the same inputs issued zero forecasts.
Interpolation between measured peaks in the same padding state covered all
40, with **0.55%** median absolute error and zero false fits. It excluded two
cases that fit their hypothetical budgets. [First retry results](clock-window/comparison.json).

The final retry records a boundary event when MLX clears its reusable buffers
immediately after the prefill log. It checks that the allocation ledger
reconciles with the runtime's printed peak. On identical raw inputs, the coarse
log window changed the ordered allocation sequence in **77 of 199** comparable
calibration traces. For example, at 768 queries on Llama it included 43 large
allocations where the marked window ended at 41. One LFM3 calibration trace
was excluded because its marker fell outside the accepted log timestamp window.
[Window comparison](window-check.json).

## Marked-window holdout results

We used another set of fixtures with a 6,144-entry vocabulary and 1,536 dense
intermediate width. We froze predictions at 1,024, 1,025, 1,537, and 1,538 input
tokens per architecture. The first forward processes one fewer token, which
tests exact block fills and one token either side of a block boundary.
Three independent ordinary runs per workload gave 120 measured peaks.

| Method | Forecasts | Median absolute error | Worst absolute error | False fits | False exclusions | Budget checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cache-aware replay | 25/40 | 0.0064% | 0.162% | 0 | 0 | 200 |
| Same-cache peak interpolation on those 25 | 25/40 | 0.029% | 0.919% | 0 | 0 | 200 |
| Same-cache peak interpolation on all cases | 40/40 | 0.430% | 2.705% | 0 | 0 | 320 |
| Nearest-prompt peak interpolation on all cases | 40/40 | 1.333% | 6.471% | 0 | 2 | 320 |

All ten architectures received a forecast at 1,537 input tokens. Five received
forecasts for all four lengths. All 25 forecasts also matched the held-out
diagnostic's ordered allocation sites and requested byte sizes. Ten cases
abstained because neighboring traces within the same cache padding used
different sites. Five lacked three examples of the matching sequence. The
nearest-prompt schedule selector abstained on all 40 cases with these calibration
inputs. On the MoE cases at 1,537 tokens, the replay estimated **136.76 MiB**
for Qwen3.5 MoE against **136.54 MiB** measured and **183.57 MiB** for GLM-4
MoE Lite against **183.42 MiB** measured. [Frozen forecasts](marked-window/frozen.json) ·
[Observations](marked-window/observations.json) · [Comparison](marked-window/comparison.json).

The same-cache interpolation baseline handles more of this within-fixture
workload. Replay offers a tighter estimate and identifies which allocations
produce it when a schedule is supported. The comparisons cover synthetic,
single-chunk active prefill on the pinned runner. Each fixture supplies its
own calibration traces. Memory fit for unseen checkpoints or long contexts,
whole-process footprint, and real out-of-memory behavior remain untested.

## Reproduce the comparisons

From the repository root, use Python 3.11 or newer. The archived inputs
contain checkpoint metadata, normalized allocation sequences, and hashes of
the raw observations. Recompiling and scoring them needs no accelerator.
An isolated copy regenerated both rounds' forecasts and scored results byte
for byte. Compiling all 40 marked-window forecasts took 0.05 seconds and
28.7 MiB peak RSS, including Python startup.

```bash
study=results/architecture-sweep
archive="$study/boundary-study"
mkdir -p "$HOME/Dump/Scratch"
work="$(mktemp -d "$HOME/Dump/Scratch/luftfit-boundary-score-XXXXXX")"
for round in clock-window marked-window; do
  flags=()
  if [ "$round" = marked-window ]; then flags=(--marker-round); fi
  python3 "$study/boundary.py" freeze "$archive/$round/calibration.json" "$work/$round-frozen.json" "${flags[@]}"
  cmp "$work/$round-frozen.json" "$archive/$round/frozen.json"
  python3 "$study/boundary.py" score "$work/$round-frozen.json" "$archive/$round/observations.json" "$work/$round-comparison.json"
  cmp "$work/$round-comparison.json" "$archive/$round/comparison.json"
done
```

Regenerate the README's 1,537-token chart from the marked-window comparison.

```bash
uv run --no-project --with matplotlib==3.10.8 python results/architecture-sweep/boundary-study/plot.py
```

For new native traces, use the pinned Homebrew binaries and the same Apple
Silicon machine class as the [original study](../report.md). The following
commands create the synthetic checkpoints and trace files in an isolated
directory. Ollama starts a private server for every cold measurement.

```bash
study=results/architecture-sweep
mkdir -p "$HOME/Dump/Scratch"
work="$(mktemp -d "$HOME/Dump/Scratch/luftfit-boundary-capture-XXXXXX")"
sh results/qwen3-plan/capture/build.sh "$work/observer"
models=(llama qwen3 qwen3_5 qwen3_5_moe lfm3 gemma4_text nemotron_h glm4_moe_lite laguna cohere2_moe)
uv run --no-project --python 3.12 --with mlx==0.32.5 --with mlx-lm==0.32.2 \
  python "$study/build_fixtures.py" "$work/fixtures" "${models[@]}" \
  --vocab-size 6144 --intermediate-size 1536 --seed 6043
python3 "$study/collect.py" "$work/fixtures" "$work/boundary-train" boundary-train \
  --observer "$work/observer" --observer-mode buffered-boundary
python3 "$study/boundary.py" freeze "$work/calibration.json" "$work/frozen.json" --capture-dir "$work" --marker-round
python3 "$study/collect.py" "$work/fixtures" "$work/boundary-holdout" marker-holdout --repeats 3
python3 "$study/collect.py" "$work/fixtures" "$work/boundary-diagnostic" marker-diagnostic \
  --observer "$work/observer" --observer-mode buffered-boundary
python3 "$study/boundary.py" score "$work/frozen.json" "$work/observations.json" "$work/comparison.json" --capture-dir "$work"
python3 "$study/boundary.py" check-windows "$work" "$work/calibration.json" "$work/window-check.json"
```

For the coarse-window retry, use vocabulary size 4,096, intermediate size
1,280, seed 2053, observer mode `buffered-caller`, and the `boundary-holdout`
and `boundary-diagnostic` workloads. Omit `--marker-round`. To repeat the
observer comparisons, generate the original fixtures with the defaults
and run `observer_check.py` with `--compare-modes`, then with
`--paired-mode buffered-caller` and `--paired-mode buffered-boundary` in
separate output directories. New traces and peaks may differ with command
completion timing.
