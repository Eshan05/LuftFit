"""Measure MLX memory during model initialization and prefill."""

import json
import sys

import mlx.core as mx

from .mlx_model import Decoder
from .spec import ModelSpec


def run(spec: ModelSpec, batch: int, seq: int, dtype: str, *, load_only: bool = False) -> dict[str, int]:
    mx.set_default_device(mx.gpu)
    mx.random.seed(0)
    model = Decoder(spec)
    if dtype != "float32":
        model.set_dtype(getattr(mx, dtype))
    mx.eval(model.parameters())
    mx.clear_cache()
    peaks = {"startup_mlx_peak_bytes": mx.get_peak_memory()}
    if load_only:
        return peaks

    mx.reset_peak_memory()
    tokens = mx.random.randint(0, spec.vocab, shape=(batch, seq))
    logits, cache = model(tokens)
    mx.eval(logits, cache)
    peaks["prefill_mlx_peak_bytes"] = mx.get_peak_memory()
    return peaks


if __name__ == "__main__":
    args = json.loads(sys.argv[1])
    peaks = run(ModelSpec(**args["spec"]), args["batch"], args["seq"], args["dtype"],
                load_only=args.get("load_only", False))
    print(json.dumps(peaks))
