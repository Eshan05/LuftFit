# LFM3 Omni context sweep

The forecast was frozen at 2026-12-07T03:43:30.263195+00:00 before generation. Cold text-only requests ran serially on a 24 GiB Apple M5 with Ollama 0.40.19 and MLX 0.32.5. The installed NVFP4 checkpoint used native BF16 KV, one slot, a maximum prefill chunk of 2,048 tokens, and a 512-token output reserve. Each row represents one fresh server and runner.

## Active prefill memory

| Total context | Prompt + output | Weights + KV | LuftFit replay | Measured MLX peak | Replay error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 15,872 + 512 | 2.41 GiB | 3.02 GiB | 3.14 GiB | -3.9% |
| 49,152 | 48,640 + 512 | 2.78 GiB | 3.36 GiB | 3.50 GiB | -3.9% |
| 65,536 | 65,024 + 512 | 2.97 GiB | 3.58 GiB | 3.73 GiB | -4.0% |
| 128,000 | 127,488 + 512 | 3.69 GiB | 4.36 GiB | 4.60 GiB | -5.2% |

The allocator counter was reset at request admission. The last prefill-chunk log gives the peak through that chunk. The replay uses its scheduler-queue completion scenario.

## Fit decisions at selected MLX budgets

| Method | Median absolute error | False fit | Correct exclusion | False exclusion | Correct fit | Indeterminate from log rounding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weights + KV | 20.4% | 6 | 2 | 0 | 11 | 1 |
| LuftFit replay | 4.0% | 1 | 7 | 0 | 11 | 1 |

The preselected budgets were 3, 3.5, 4, 4.5, 5 GiB of MLX active memory. The thresholds are hypothetical. Multiple comparisons reuse each measured peak. A rounded value at the threshold is undecided.

The frozen 96K forecast was 3.96 GiB. The 128,000-token run crossed 4 GiB at 83,968 prompt tokens, reaching 4.01 GiB. This was within the first 97,748 tokens, which were identical to the 96K prompt. The fit counts cover the four measured configurations.

## Process footprint and speed

| Total context | Startup p95 | Prefill p95 | Decode p95 | Runner lifetime peak | Prefill | Decode tok/s | Swap-in / swap-out pages |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 2.14 GiB | 3.47 GiB | 2.78 GiB | 3.51 GiB | 14.6 s | 77.1 | 0 / 0 |
| 49,152 | 2.39 GiB | 4.03 GiB | 3.54 GiB | 4.13 GiB | 56.1 s | 60.4 | 0 / 0 |
| 65,536 | 2.44 GiB | 4.36 GiB | 4.03 GiB | 4.58 GiB | 94.5 s | 25.9 | 0 / 0 |
| 128,000 | 2.38 GiB | 5.61 GiB | 5.34 GiB | 5.91 GiB | 326.1 s | 24.2 | 0 / 0 |

The p95 figures are time-weighted samples of Ollama server plus runner footprint. The cache-miss, final prompt-chunk and request-finished logs approximate the phase boundaries. The OS runner high-water mark covers its whole lifetime. Paging counters are host-wide, with page-ins and page-outs preserved separately from swap in the JSON.

This is a held-out context sweep on a previously tested model. The peak results apply to this runtime and configuration. The source fixes prefill chunk size and uses native floating-point KV on LFM3, so the sweep cannot measure changes from quantizing the KV cache or reducing the chunk size.

## Check the saved forecast

The repository keeps the [frozen forecast](forecast.json), the
[archived run records](evidence/), and the [text config](config.json) for the
installed checkpoint. Rebuilding the summary extracts the active-memory
peaks, sampled footprint statistics, runner lifetime peaks, and host paging deltas.

Run the metadata-only replay from the repository root. The
`scheduler_queue_peak_bytes` scenario should return 4.36 GiB for the 127,488-token
prompt from the 128,000-token context.

```bash
uv run --no-project --python 3.12 --with-editable . \
  python -m luftfit.ollama_command_buffers --config results/omni/config.json \
  --weight-bytes 2373215432 --prompt 127488 --linear-storage nvfp4
```

From the repository root, regenerate `measurements.json` using the
[archived run records](evidence/). The event logs retain timestamps, token
counters, and allocator readings. The run records retain memory samples,
paging totals, and the timing counters used in the report. The
[full rebuild](../../docs/studies.md#rebuild-derived-results) verifies the summary hash.

```bash
mkdir -p "$HOME/Dump/Scratch"
run_dir="$(mktemp -d "$HOME/Dump/Scratch/luftfit-omni-score-XXXXXX")"
python3 results/omni/summarize.py --output "$run_dir/measurements.json"
```

To collect new measurements, use Apple silicon with Ollama 0.40.19 and the
installed NVFP4 `lfm3-omni:latest` checkpoint. Compare its manifest digest
against the archived [forecast](forecast.json) to confirm the checkpoint
revision. The freeze script reads the local tensor headers and tokenizer to
generate the synthetic prompts. The collector serves each context in its own
temporary local Ollama process.

```bash
run_dir="$(mktemp -d)"
uv run --no-project --python 3.12 --with-editable . --with tokenizers==0.23.3 \
  python results/omni/freeze.py "$run_dir/forecast"
uv run --no-project --python 3.12 --with-editable . \
  python results/omni/collect.py --forecast "$run_dir/forecast/forecast.json" \
  --output "$run_dir/runs" 16384 49152 65536 128000
python3 results/omni/summarize.py --forecast "$run_dir/forecast/forecast.json" \
  --runs "$run_dir/runs" --output "$run_dir/measurements.json"
```

Set `--models-dir` on both scripts if your model cache is outside the default
Ollama directory. The full 128,000-token prefill took about five and a half
minutes on the test Mac. The collector writes live logs to the chosen run
directory, where they can include local paths.
