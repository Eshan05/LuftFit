# SmolLM2 inference configuration sweep

We froze [metadata estimates](frozen.json) for ten explicit configurations,
then profiled each configuration three times with cold processes on Apple M5
with MLX-LM 0.32.2 and MLX 0.32.5. We used the BF16 and affine 4-bit variants
from the [weight-format study](../validation/quantized-weights.json). The
default workload was a 6,144-token prompt, up to 128 generated tokens, and
one request. Each row changes only the options named in the
[manifest](manifest.json). The two single-request cases use the same generator.

The budget for this comparison was 768 MiB lifetime process peak and 640 MiB
decode process p95. Memory columns are the maxima across three trials.
First response includes prefill, the first sampled token, and stream
synchronization, after startup.

| Configuration | Process peak (MiB) | Decode p95 (MiB) | Median first response (ms) | Fits both |
| --- | ---: | ---: | ---: | --- |
| BF16, prefill step 512 | 815.8 | 713.2 | 433 | |
| BF16, prefill step 1,024 | 937.0 | 704.2 | 373 | |
| BF16, prefill step 2,048 | 1,032.4 | 726.2 | 379 | |
| BF16, step 512 with buffer clear | 815.6 | 504.2 | 433 | |
| BF16, 3,072 prompt tokens | 786.5 | 557.4 | 160 | |
| BF16, 64 output tokens | 937.1 | 703.8 | 373 | |
| BF16, two requests of 3,072 tokens each | 1,096.4 | 729.7 | 276 | |
| Affine 4-bit weights, step 1,024 | 750.6 | 536.8 | 376 | Yes |
| BF16 weights and floating-point KV, single request | 925.4 | 502.5 | 286 | |
| BF16 weights and 4-bit KV, single request | 983.9 | 413.2 | 797 | |

For the original workload, reducing the chunk from 2,048 to 512 lowered the
process peak by 216.6 MiB but increased time to first response by about 54 ms.
Clearing unused buffers after prefill reduced decode p95 by 209.0 MiB at
step 512. The lifetime peak stayed close to 816 MiB because it had already
been reached during prefill. Quantizing KV reduced decode p95 by 89.3 MiB in
the single-request comparison, but raised the lifetime peak by 58.5 MiB.
Only the affine 4-bit weight variant cleared both budgets. The inputs are
synthetic tokens. This benchmark does not establish output quality equivalence
across precisions. [Saved trials and recommendations](measurements.json).

## Reproduce

From the repository root, regenerate the metadata estimates without weights.

```bash
PYTHONPATH=src python3 -m luftfit.mlx_configurations results/configurations/manifest.json \
  --budget-mib 768 --decode-p95-budget-mib 640
```

To rerun profiling on Apple silicon, set `bf16_checkpoint` to a local snapshot of
the [pinned SmolLM2-135M revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/28e66ca6931668447a3bac213f23d990ad3b0e2b).
Set `affine4_checkpoint` to the absolute path of a new directory. The
[export script](export_affine4.py) converts the local weights to affine 4-bit
with group size 64 and verifies both files against the [source record](sources.json).
Run from the repository root.

```bash
uv run --no-project --python 3.12 --with mlx==0.32.5 --with mlx-lm==0.32.2 \
  python results/configurations/export_affine4.py "$bf16_checkpoint" "$affine4_checkpoint"
```

With both checkpoints present, run the sweep.

```bash
mkdir -p "$HOME/Dump/Scratch"
work="$(mktemp -d "$HOME/Dump/Scratch/luftfit-configurations-XXXXXX")"
cp results/configurations/manifest.json "$work/"
cp -R results/configurations/metadata "$work/"
mkdir "$work/checkpoints"
ln -s "$bf16_checkpoint" "$work/checkpoints/bf16"
ln -s "$affine4_checkpoint" "$work/checkpoints/affine4"
uv run --no-project --python 3.12 --with-editable '.[mlx]' \
  python -m luftfit.mlx_configurations "$work/manifest.json" --measure --trials 3 \
  --budget-mib 768 --decode-p95-budget-mib 640 --freeze "$work/frozen.json" \
  > "$work/measurements.json"
```

A new capture can vary with memory pressure and Metal completion timing.
