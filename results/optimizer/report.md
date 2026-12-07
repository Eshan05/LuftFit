# Inference configuration search

LuftFit generates combinations of weight format, KV format, prefill step,
prompt length, output reserve, concurrent requests, and allocator clearing.
Workload minimums, model context, runtime compatibility, and any supplied
quality floor constrain the search. The search reads checkpoint metadata
before it opens any weights.

The dense BF16 path uses the existing allocator replay. Other supported
cache layouts contribute weight and KV sizes plus a workspace proxy. The
optimizer also uses estimated bytes traversed during prefill and decode as
relative measures of work. These are ordering signals. They do not establish
whole-process fit, p95, latency, or throughput. The shortlist prioritizes
modeled cost and covers different precisions within the verification budget.
Local verification measures only the proposed candidates. The verified
frontier compares observed improvements in time to first response, decode
throughput, memory, and workload capacity. Quality scores enter those
comparisons when supplied on a shared task-specific scale. Unknown scores
keep alternative precisions in separate groups.

## Held-out search audit

We revised the precision coverage rule on a pilot, then froze plans for
two new prompt and output lengths before running either shortlist. Each
configuration ran three times on Apple M5 with MLX-LM 0.32.2 and MLX 0.32.5.
The remaining configurations ran afterward solely to assess the selection.
The workloads fixed prompt, output, and concurrency and varied weight
format, KV format, prefill step, and cache clearing. Quality was left
unscored. Memory limits apply to the worst observed process peak and
decode p95 across the three trials.

| Workload | Peak / decode p95 budget (MiB) | Shortlist / candidate grid | Measured fits found | Measured frontier points found |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M, 5,377 prompt + 96 output tokens | 768 / 640 | 5 / 24 | 2 of 6 | 2 of 5 |
| Synthetic Qwen3, 3,472 prompt + 80 output tokens | 300 / 220 | 5 / 12 | 4 of 10 | 4 of 10 |

The search found a verified fit on both workloads after profiling **10 of
36 candidates**. It found at least one fit in every precision group that
contained a fit. For SmolLM2 with 4-bit weights and floating-point KV, its
fastest shortlisted fit took **380 ms** to first response. The full search
found a **323 ms** fit in that group. For Qwen3 with floating-point KV the
corresponding results were **37.2 ms** and **35.5 ms**. The search found the
fastest measured fit in both 4-bit KV groups. These are observations from
the tested lengths and device. The shortlist makes no guarantee that it
recovers the full measured frontier.

[SmolLM2 search](heldout-smollm2/search.json) ·
[Frozen plan](heldout-smollm2/frozen.json) ·
[Shortlist measurements](heldout-smollm2/shortlist.json) ·
[Full-grid audit](heldout-smollm2/audit.json).

[Qwen3 search](heldout-qwen3/search.json) ·
[Frozen plan](heldout-qwen3/frozen.json) ·
[Shortlist measurements](heldout-qwen3/shortlist.json) ·
[Full-grid audit](heldout-qwen3/audit.json).

## Reproduce

Regenerate both plans and audit scores from the repository root. This part
uses Python 3.11 or newer and does not load a checkpoint.

```bash
mkdir -p "$HOME/Dump/Scratch"
work="$(mktemp -d "$HOME/Dump/Scratch/luftfit-optimizer-audit-XXXXXX")"
for spec in heldout-smollm2:768:640 heldout-qwen3:300:220; do
  IFS=: read -r name budget p95 <<< "$spec"
  study="results/optimizer/$name"
  PYTHONPATH=src python3 -m luftfit.mlx_optimize "$study/search.json" \
    --budget-mib "$budget" --decode-p95-budget-mib "$p95" --shortlist 5 \
    --freeze "$work/$name-frozen.json" > /dev/null
  cmp "$study/frozen.json" "$work/$name-frozen.json"
  PYTHONPATH=src python3 results/optimizer/evaluate.py "$work/$name-frozen.json" \
    "$study/shortlist.json" "$work/$name-audit.json" --saved-complement "$study/audit.json"
  cmp "$study/audit.json" "$work/$name-audit.json"
done
```

The synthetic 128K case took **0.58 seconds** and **23.5 MiB** peak RSS
on Apple M5, including Python startup. The archive includes the
[12-candidate search](cost-128k/search.json), [forecast](cost-128k/forecast.json),
and [original timing](cost-128k/timing.json). Recheck the forecast and measure
the cost on macOS with the same `work` directory.

```bash
cost=results/optimizer/cost-128k
PYTHONPATH=src /usr/bin/time -l python3 -m luftfit.mlx_optimize "$cost/search.json" \
  --budget-mib 4096 > "$work/cost-128k.json"
cmp "$cost/forecast.json" "$work/cost-128k.json"
```

For live verification, use the SmolLM2 checkpoint variants from the
[configuration sweep](../configurations/report.md). The synthetic Qwen3
checkpoint was generated with the [fixture builder](../architecture-sweep/build_fixtures.py)
using `qwen3 --vocab-size 6144 --intermediate-size 1536 --seed 6043`.
The [SmolLM2](heldout-smollm2/checkpoints.json) and
[Qwen3](heldout-qwen3/checkpoints.json) records identify the exact tensor payloads.
Stage the optimizer and configuration files in Scratch so the relative config
paths remain valid. Set the checkpoint paths in the staged search manifest.

```bash
uv run --no-project --python 3.12 --with-editable '.[mlx]' \
  python -m luftfit.mlx_optimize "$study/search.json" \
  --budget-mib "$budget" --decode-p95-budget-mib "$p95" --shortlist 5 --verify \
  --freeze "$work/$name-frozen.json" > "$work/$name-shortlist.json"
uv run --no-project --python 3.12 --with-editable '.[mlx]' \
  python results/optimizer/evaluate.py "$work/$name-frozen.json" \
  "$work/$name-shortlist.json" "$work/$name-audit.json" --manifest "$study/search.json"
```

Use a fresh output directory for live captures. The second command runs every
remaining configuration and is needed only to audit search coverage.
