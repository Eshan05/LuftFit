"""Freeze an Omni forecast and build synthetic prompts for each context."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import struct

from tokenizers import Tokenizer

from luftfit import mlx_command_buffers, ollama_command_buffers, ollama_peak

from collect import MANIFEST


def freeze(model_root, output):
    manifest_path = model_root / MANIFEST
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    layers = {layer.get("name"): layer for layer in manifest["layers"] if layer.get("name")}

    def blob(row):
        return model_root / "blobs" / row["digest"].replace(":", "-")

    config = json.loads(blob(layers["config.json"]).read_bytes())
    manifest_format = json.loads(blob(manifest["config"]).read_bytes())["file_type"]
    if manifest_format != "nvfp4":
        raise ValueError("The Omni checkpoint must use NVFP4 weights")
    weights = Counter()
    for row in manifest["layers"]:
        if not row["mediaType"].endswith(".tensor"):
            continue
        with blob(row).open("rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            if not 0 < length < 32768:
                raise ValueError("Unexpected tensor header")
            tensors = json.loads(f.read(length))
        group = row["name"].split(".")
        module = ".".join(group[:2]) if group[0] == "model" else group[0]
        for key, item in tensors.items():
            if key != "__metadata__":
                start, end = item["data_offsets"]
                weights[module] += end - start

    text_config = config["text_config"]
    (output / "config.json").write_text(json.dumps(text_config, indent=2) + "\n")
    tokenizer = Tokenizer.from_file(str(blob(layers["tokenizer.json"])))
    text = "".join(
        f"Record {n}: The library catalog tracks the inventory of each branch, including current shelf counts, returns, and transfer requests. "
        f"Branch {(n * 17) % 91} checked section {(n * 3) % 211} and moved {(n * 23) % 53} items into storage.\n"
        for n in range(1, 5900)
    )
    corpus = tokenizer.encode(text, add_special_tokens=False).ids
    suffix = (
        "\nNow write a detailed inventory training manual in 80 numbered paragraphs. "
        "Use full sentences and concrete examples in each paragraph. Begin immediately with paragraph 1."
    )
    contexts = (16384, 32768, 49152, 65536, 98304, text_config["max_position_embeddings"])
    output_tokens = 512
    cases = []
    for context in contexts:
        length = context - output_tokens
        count = length - len(tokenizer.encode(suffix, add_special_tokens=False).ids) - 12
        stem = tokenizer.decode(corpus[:count]) + "\n"
        for padding in range(40):
            prompt = stem + " note" * padding + suffix
            actual = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
            if actual == length:
                break
        else:
            raise RuntimeError(f"Could not construct the {length}-token prompt")
        path = output / f"prompt-{context}.txt"
        path.write_text(prompt)
        payload_bytes = sum(weights.values())
        storage = ollama_peak.estimate(text_config, payload_bytes, prompt=length)["weights_plus_cache_peak_bytes"]
        replay = ollama_command_buffers.estimate(
            text_config, payload_bytes, prompt=length, nvfp4=True, ops_limit=40, elements_limit_mib=40,
        )
        cases.append({"context": context, "input_tokens": length, "max_output_tokens": output_tokens,
                      "prompt_file": path.name, "prompt_sha256": sha256(path.read_bytes()).hexdigest(),
                      "weights_plus_cache_bytes": storage, "replay": replay})

    plan = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ollama": "0.40.19", "mlx": "0.32.5", "model": "lfm3-omni:latest", "quantization": manifest_format,
        "manifest_sha256": sha256(raw).hexdigest(), "tensor_payload_bytes": sum(weights.values()),
        "tensor_payload_bytes_by_module": dict(weights),
        "budget_metric": "MLX active prefill peak through the last prompt chunk",
        "hypothetical_active_budgets_gib": [3, 3.5, 4, 4.5, 5],
        "forecast_scope": "Single cold text request, native MLX BF16 KV. Baseline covers prefill weights and cache storage. Replay models in-flight compute and cache lifetimes. Neither forecasts process footprint or p95. The scheduler-queue scenario is scored as a point prediction.",
        "source_hashes": {module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
                          for module in (mlx_command_buffers, ollama_command_buffers, ollama_peak)},
        "cases": cases,
    }

    with (output / "forecast.json").open("x") as target:
        json.dump(plan, target, indent=2)
        target.write("\n")
    for row in cases:
        print(row["context"], *(round(size / 2**30, 3) for size in [
            row["weights_plus_cache_bytes"],
            row["replay"]["completed_on_submit_peak_bytes"]["bytes"],
            row["replay"]["scheduler_queue_peak_bytes"]["bytes"],
        ]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the forecast and prompts")
    parser.add_argument("--models-dir", type=Path,
                        default=Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models")))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    freeze(args.models_dir.expanduser().resolve(), args.output)


if __name__ == "__main__":
    main()
