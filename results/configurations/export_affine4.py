"""Recreate the affine 4-bit SmolLM2 checkpoint from a local BF16 snapshot."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify_checkpoint(directory, variant, expected_hash):
    expected_config = json.loads((HERE / f"metadata/{variant}.json").read_text())
    if json.loads((directory / "config.json").read_text()) != expected_config:
        raise ValueError(f"{variant} config does not match the archived configuration")
    with (directory / "model.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"{variant} weights do not match the archived SHA-256")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="local BF16 checkpoint directory")
    parser.add_argument("destination", type=Path, help="new affine4 checkpoint directory")
    args = parser.parse_args()

    sources = json.loads((HERE / "sources.json").read_text())
    export = sources["affine4"]
    for package, field in (("mlx", "mlx"), ("mlx-lm", "mlx_lm")):
        if version(package) != export[field]:
            parser.error(f"{package} {export[field]} is required to reproduce the checkpoint")

    from mlx_lm.utils import load_model, quantize_model, save_config, save_model

    source = export["source_variant"]
    verify_checkpoint(args.source, source, sources[source]["model_safetensors_sha256"])
    args.destination.mkdir(exist_ok=False)
    model, config = load_model(args.source, lazy=True)
    model, config = quantize_model(model, config, **export["quantization"])
    save_model(args.destination, model, donate_model=True)
    save_config(config, args.destination / "config.json")
    verify_checkpoint(args.destination, "affine4", export["model_safetensors_sha256"])


if __name__ == "__main__":
    main()
