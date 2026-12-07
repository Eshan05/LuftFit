# Estimator comparison inputs

These outputs support the [estimator comparisons](../../../../docs/studies.md#comparisons-with-other-estimators).
The [input manifest](../manifest.json) records the original and archived hashes.
The [comparison archive](../../peer-comparison.json) groups llmfit and GPUStack
outputs by tool and context length. The llmfit records retain model and plan
fields and omit machine-dependent fit, speed, and upgrade suggestions. The
GPUStack and [Ollama outputs](ollama-estimate.jsonl) are complete.

## llmfit

Use the bundled model catalog in [llmfit v1.1.22](https://github.com/AlexsJones/llmfit/releases/tag/v1.1.22).
Compare `minimum.vram_gb` and the `fp16` entry in `kv_alternatives`.

```bash
for context in 32768 65536 131072; do
  llmfit plan google/gemma-4-12B-it --context "$context" \
    --quant mlx-4bit --kv-quant fp16 --json
done
```

## GPUStack

Use [`gguf-parser` v0.29.0](https://github.com/gpustack/gguf-parser-go/releases/tag/v0.29.0)
and set `gguf` to a local `granite-4.2-8b-Q6_K.gguf` from the pinned
[Granite revision](https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/tree/40810e10af3567962da08f06a982d795f4238bd5).
If you only need the estimates, fetch the 3.4 MiB metadata header and create a
sparse file with the original logical size. This fixture is for `gguf-parser`.

```bash
mkdir -p "$HOME/Dump/Scratch"
work="$(mktemp -d "$HOME/Dump/Scratch/luftfit-granite-header-XXXXXX")"
gguf="$work/granite-q6k.gguf"
curl -fsSL --range 0-3571839 --max-filesize 3571840 \
  https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/40810e10af3567962da08f06a982d795f4238bd5/granite-4.2-8b-Q6_K.gguf \
  -o "$work/granite-q6k.header" && python3 - "$work/granite-q6k.header" "$gguf" <<'PY'
import hashlib
from pathlib import Path
import sys

header = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(header).hexdigest() != "a4ccf64e6474724bc6acfcf6c47e74d055ea1919430b2ddd37411f08b0375624":
    raise SystemExit("Granite GGUF header digest differs")
with Path(sys.argv[2]).open("xb") as fixture:
    fixture.write(header)
    fixture.truncate(7_216_480_384)
PY
```

The comparison uses `estimate.items[0].vrams[0].nonuma` in bytes with one slot,
FP16 KV, batch size 2,048, and microbatch size 512.

```bash
for context in 8192 16384; do
  gguf-parser --path "$gguf" --ctx-size "$context" --flash-attention --estimate --json
done
```

## Ollama MLX preflight

Run from the repository root with Go 1.22 or newer and Python 3.11 or newer.
The [adapter](adapt_ollama.py) checks the SHA-256 of the pinned upstream source
and replaces the registry lookup with [local metadata](ollama-metadata-input.go).
The [manifest](ollama-manifest.json) gives the aggregate byte count of the
checkpoint's tensor layers. The estimator uses that sum and the archived
[text configuration](../../../omni/config.json).

```bash
study=results/validation/inputs/peer-comparison
mkdir -p "$HOME/Dump/Scratch"
work="$(mktemp -d "$HOME/Dump/Scratch/luftfit-peer-comparison-XXXXXX")"
curl -fsSL https://raw.githubusercontent.com/ollama/ollama/3aab6ed161ecf88ecc3fa41b16101968423bfb08/mlxrunner/estimate.go \
  -o "$work/upstream.go"
python3 "$study/adapt_ollama.py" "$work/upstream.go" "$work/estimate.go"
cp "$study/ollama-metadata-input.go" "$work/"
go run "$work/ollama-metadata-input.go" "$work/estimate.go" \
  "$study/ollama-manifest.json" results/omni/config.json > "$work/ollama-estimate.jsonl"
cmp "$study/ollama-estimate.jsonl" "$work/ollama-estimate.jsonl"
```
