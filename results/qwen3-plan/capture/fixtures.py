"""Create local random-weight variants while keeping the Qwen3 runner and quantizer fixed."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import struct
import subprocess

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3 import Model, ModelArgs

from run_native import OLLAMA, server


HERE = Path(__file__).resolve().parent
GEOMETRIES = {"base": (768, 2048), "width": (1024, 2048), "ffn": (768, 2560),
              "holdout": (896, 2304), "followup": (1024, 2304)}


def inspect(store, config_path):
    manifest_path, = (store / "manifests-v2").rglob("latest")
    raw = manifest_path.read_bytes()
    weights = 0
    phys = 0
    projection = {}
    for layer in json.loads(raw)["layers"]:
        if not layer["mediaType"].endswith(".tensor"):
            continue
        with (store / "blobs" / layer["digest"].replace(":", "-")).open("rb") as handle:
            length, = struct.unpack("<Q", handle.read(8))
            assert 0 < length < 65536
            headers = json.loads(handle.read(length))
        for name, entry in headers.items():
            if name == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            size = end - start
            weights += size
            phys += ((size + 16383) // 16384) * 16384 if size > 16384 else size
        if layer["name"] + ".scale" in headers:
            weight = headers[layer["name"]]
            scale = headers[layer["name"] + ".scale"]
            ratio = weight["shape"][-1] // scale["shape"][-1]
            projection[layer["name"].split(".")[-2]] = {2: "nvfp4", 8: "mxfp8"}[ratio]
    record = {
        "config": json.loads(config_path.read_bytes()),
        "weight_bytes": weights, "aligned_weight_bytes": phys,
        "projections": projection, "manifest_sha256": sha256(raw).hexdigest(),
    }
    return record


def create(label, directory):
    hidden, intermediate = GEOMETRIES[label]
    folder = directory / f"{label}-fixture"
    folder.mkdir(exist_ok=False)
    config = json.loads((HERE / "base-config.json").read_text())
    config.update(hidden_size=hidden, intermediate_size=intermediate)
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(HERE / name, folder / name)
    mx.random.seed(1729)
    model = Model(ModelArgs.from_dict(config))
    weights = {}
    for name, param in tree_flatten(model.parameters()):
        weight = (mx.random.normal(param.shape, dtype=mx.bfloat16) * 0.015
                  if param.ndim > 1 else mx.ones(param.shape, dtype=mx.bfloat16))
        mx.eval(weight)
        weights[name] = weight
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    modelfile = folder / "Modelfile"
    modelfile.write_text(f"FROM {folder}\n")
    store = directory / f"{label}-store"
    name = f"luftfit-qwen3-{label}:latest"
    with server(store, directory / f"{label}-create.log") as (_, env):
        with (directory / f"{label}-import.log").open("x") as log:
            subprocess.run([OLLAMA, "create", name, "-f", modelfile, "-q", "nvfp4"],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    record = inspect(store, folder / "config.json")
    (directory / f"{label}-metadata.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("labels", nargs="+", choices=GEOMETRIES)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for label in args.labels:
        row = create(label, directory)
        print(label, row["weight_bytes"], row["projections"], flush=True)


if __name__ == "__main__":
    main()
