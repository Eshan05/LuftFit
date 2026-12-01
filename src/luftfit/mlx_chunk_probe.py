"""Probe selected chunks of the generated MLX-LM prefill fixture."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def selected_chunks(prompt: int, step: int) -> list[tuple[int, int]]:
    """Select the first chunk, last two full chunks, and any final tail."""
    if prompt < 2 or step < 1:
        raise ValueError("The prompt needs at least two tokens and the chunk size must be positive")
    scheduled = [(prefix, min(step, prompt - 1 - prefix)) for prefix in range(0, prompt - 1, step)]
    full = [chunk for chunk in scheduled if chunk[1] == step]
    return sorted({scheduled[0], *full[-2:], scheduled[-1]})


def seeded_caches(config, batch: int, prefix: int, step: int):
    import mlx.core as mx
    from mlx_lm.models.cache import BatchKVCache, BatchRotatingKVCache

    caches = []
    for kind in config["layer_types"]:
        if kind == "sliding_attention":
            window = config["sliding_window"]
            cache = BatchRotatingKVCache(window, [0] * batch)
            heads, dim = config["num_key_value_heads"], config["head_dim"]
            rows = min(prefix, window - 1 + step)
        else:
            cache = BatchKVCache([0] * batch)
            heads, dim = config["num_global_key_value_heads"], config["global_head_dim"]
            rows = (prefix + cache.step - 1) // cache.step * cache.step
        if prefix:
            shape = (batch, heads, rows, dim)
            key = mx.contiguous(mx.full(shape, 0.025, dtype=mx.bfloat16))
            value = mx.contiguous(mx.full(shape, 0.05, dtype=mx.bfloat16))
            offset = mx.full((batch,), prefix, dtype=mx.int32)
            if kind == "sliding_attention":
                left_padding = mx.full((batch,), rows - prefix, dtype=mx.int32)
                cache.state = key, value, offset, left_padding, window, prefix, rows, False
            else:
                cache.state = key, value, offset, cache.left_padding, prefix
        caches.append(cache)
    return caches


def measure_chunk(checkpoint: Path, batch: int, prefix: int, count: int, step: int) -> dict:
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import BatchRotatingKVCache
    from mlx_lm.utils import load_model

    mx.set_default_device(mx.gpu)
    model, config = load_model(checkpoint, lazy=False, strict=True)
    caches = seeded_caches(config, batch, prefix, step)
    inputs = mx.array(np.random.default_rng(0).integers(
        1, config["vocab_size"], (batch, count), dtype=np.int32
    ))
    mx.eval(inputs, [cache.state for cache in caches])
    mx.synchronize()
    mx.clear_cache()

    before = mx.get_active_memory()
    mx.reset_peak_memory()
    model(inputs, cache=caches)
    # Match MLX-LM prefill by evaluating the cache state and letting unused logits be discarded.
    mx.eval([cache.state for cache in caches])
    mx.synchronize()

    for cache in caches:
        end = cache._offset if isinstance(cache, BatchRotatingKVCache) else cache._idx
        if end != prefix + count:
            raise RuntimeError("Seeded cache did not advance through the selected chunk")
    return {
        "prefix_tokens": prefix,
        "chunk_tokens": count,
        "active_before_bytes": before,
        "active_after_bytes": mx.get_active_memory(),
        "active_peak_bytes": mx.get_peak_memory(),
    }


def probe_selected_chunks(checkpoint: Path, batch: int, prompt: int, step: int) -> list[dict]:
    command = [sys.executable, "-m", "luftfit.mlx_chunk_probe", str(checkpoint), str(batch)]
    return [
        json.loads(subprocess.check_output(
            [*command, str(prefix), str(count), str(step)], text=True, timeout=120
        ))
        for prefix, count in selected_chunks(prompt, step)
    ]


if __name__ == "__main__":
    from .experiment import FIXTURE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Generated LuftFit study fixture only")
    for name in ("batch", "prefix", "count", "step"):
        parser.add_argument(name, type=int)
    args = parser.parse_args()
    if args.batch < 1 or args.prefix < 0 or not 1 <= args.count <= args.step or args.prefix % args.step:
        parser.error("Expected a positive batch and a chunk aligned with the prefill schedule")
    if json.loads((args.checkpoint / "config.json").read_text()) != FIXTURE:
        parser.error("The selected-chunk probe requires the generated LuftFit fixture")
    print(json.dumps(measure_chunk(args.checkpoint, args.batch, args.prefix, args.count, args.step)))
