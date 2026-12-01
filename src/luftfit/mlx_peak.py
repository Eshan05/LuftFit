"""Estimate active and allocator-managed peaks for dense BF16 MLX-LM batches."""

import argparse
from dataclasses import dataclass
from itertools import chain, repeat
import json
from pathlib import Path
from typing import Iterator

from .mlx_allocator import MetalBufferPool
from .mlx_kv import CACHE_STEP, KVLayout, cache_capacity_after_update
from .mlx_prefill import ATTENTION_PATHS


@dataclass(frozen=True)
class Forward:
    phase: str
    offset: int
    queries: int
    capacity: int
    split: bool
    clear_before: bool

    @property
    def keys(self) -> int:
        return self.offset + self.queries


def schedule(prompt: int, output: int, step: int, clear_after_prefill: bool = False) -> Iterator[Forward]:
    """Follow BatchGenerator's equal-length chunking, split, prime and lookahead."""
    if min(prompt, output, step) < 1:
        raise ValueError("Prompt, output and prefill step must be positive")
    full, tail = divmod(prompt - 1, step)
    queries = chain(repeat(step, full), (tail,) if tail else (), repeat(1, output + 1))
    capacity = offset = 0
    for count in queries:
        capacity = cache_capacity_after_update(capacity, offset, count)
        decode = offset > prompt
        clear = (0 < offset < prompt or offset == prompt - 1
                 or (decode and (offset - prompt) % 512 == 0)
                 or (clear_after_prefill and offset == prompt + 1))
        yield Forward("decode" if decode else "prefill", offset, count, capacity,
                      offset == prompt - 1 and offset > 0, clear)
        offset += count


def _layout(config: dict) -> tuple[dict, KVLayout]:
    if config.get("quantization") or config.get("quantization_config"):
        raise ValueError("The replay currently requires an unquantized checkpoint")
    config = config.get("text_config", config)
    if config.get("model_type") not in ("llama", "qwen2", "qwen3"):
        raise ValueError("The replay requires the MLX-LM dense Llama or Qwen2/3 decoder path")
    layout = KVLayout.from_config(config)
    if layout.layers != config["num_hidden_layers"]:
        raise ValueError("The replay requires standard full-attention KV caches")
    if min(config[key] for key in ("hidden_size", "intermediate_size", "vocab_size")) < 1:
        raise ValueError("Hidden, intermediate and vocabulary sizes must be positive")
    return config, layout


def _run_schedule(config, layout, weights, batch, forwards, attention, probes, page_size, deferred, prompt_seed):
    pool = MetalBufferPool(page_size)
    cache = [None] * layout.layers
    weight_phase = {"active_peak_bytes": weights, "managed_peak_bytes": weights}
    phases = {"startup": weight_phase}
    phase = "prefill"
    old_capacity = 0
    kv_row = 2 * batch * layout.kv_heads * layout.head_dim

    def finish_phase():
        phases[phase] = {
            "active_peak_bytes": weights + pool.peak_live_bytes,
            "managed_peak_bytes": weights + pool.peak_managed_bytes,
            "reusable_bytes_at_end": pool.reusable_bytes,
        }

    for forward in forwards:
        if forward.phase != phase:
            finish_phase()
        if forward.clear_before:
            pool.clear()
        if forward.phase != phase:
            pool.reset_peaks()
            phase = forward.phase

        tokens = batch * forward.queries
        hidden = 2 * tokens * config["hidden_size"]
        query = 2 * tokens * layout.query_heads * layout.head_dim
        kv_projection = kv_row * forward.queries
        intermediate = 2 * tokens * config["intermediate_size"]
        generating = forward.offset >= prompt_seed
        mask = [] if layout.layers == 1 and not generating else [pool.allocate(tokens * forward.keys)]
        residual = pool.allocate(hidden)
        grows = forward.capacity > old_capacity
        # A batched slice write can lose donation while a prior reader keeps a view.
        copies = deferred and forward.queries == 1 and old_capacity and not grows
        scratch = probes.get((forward.queries, forward.keys))
        if scratch is None:
            score = 2 * tokens * layout.query_heads * forward.keys if attention == "materialized" else 0
            scratch = query + score
        retired = []
        for layer, source in enumerate(cache):
            # Prefill evaluates the cache, so the last layer only needs to
            # reach its K/V write. Priming and decode also need the logits.
            cache_only = not generating and layer == layout.layers - 1
            projection_sizes = (hidden, kv_projection, kv_projection)
            if not cache_only:
                projection_sizes += (query,)
            projections = [pool.allocate(size) for size in projection_sizes]
            old = []
            if forward.split:
                old.extend(source)
                source = [pool.allocate(old_capacity * kv_row) for _ in range(2)]
            if grows or copies:
                if source is not None:
                    old.extend(source)
                padding = [pool.allocate(kv_row * ((forward.queries + CACHE_STEP - 1) // CACHE_STEP)
                                         * CACHE_STEP) for _ in range(2)] if grows and source is not None else []
                cache[layer] = [pool.allocate(forward.capacity * kv_row) for _ in range(2)]
                for item in padding:
                    pool.recycle(item)
            else:
                cache[layer] = source
            if not cache_only:
                # Scratch includes the attention output and excludes its inputs.
                projections.extend((pool.allocate(scratch), residual))
                residual = pool.allocate(hidden)
            for item in projections:
                pool.recycle(item)
            if not cache_only:
                mlp = [pool.allocate(size) for size in (hidden, intermediate, intermediate, intermediate, hidden)]
                for item in mlp:
                    pool.recycle(item)
            if deferred:
                retired.extend(old)
            else:
                for item in old:
                    pool.recycle(item)
        if generating:
            logits = pool.allocate(2 * tokens * config["vocab_size"])
            logprobs = pool.allocate(2 * tokens * config["vocab_size"])
            pool.recycle(logits)
            pool.recycle(logprobs)
        for item in (*mask, residual, *retired):
            pool.recycle(item)
        old_capacity = forward.capacity
    finish_phase()
    return phases


def estimate(config: dict, weights: int, *, prompt: int, output: int, batch: int = 1,
             prefill_step: int = 512, attention: str = "unknown", page_size: int = 16384,
             clear_after_prefill: bool = False, attention_probes: dict[tuple[int, int], int] | None = None) -> dict:
    """Replay plausible release orders. Report scenarios as estimates, with no fit verdict."""
    config, layout = _layout(config)
    if min(prompt, output, batch, prefill_step) < 1 or weights < 1 or attention not in ATTENTION_PATHS:
        raise ValueError("Expected positive workload dimensions and weight bytes, and a valid attention path")
    probes = attention_probes or {}
    if any(size < 1 for size in probes.values()):
        raise ValueError("Attention probe bytes must be positive")
    row = 4 * batch * layout.layers * layout.kv_heads * layout.head_dim
    return {
        "runtime": "MLX-LM 0.32.2 dense BF16 BatchGenerator",
        "prompt_tokens": prompt, "output_tokens": output, "batch": batch, "prefill_step": prefill_step,
        "attention_fallback": attention, "clear_after_prefill": clear_after_prefill,
        "weights_bytes": weights,
        "weights_plus_kv_bytes": {
            "startup": weights, "prefill": weights + (prompt + 1) * row,
            **({"decode": weights + (prompt + output) * row} if output > 1 else {}),
        },
        "scenarios": {
            name: _run_schedule(config, layout, weights, batch,
                                schedule(prompt, output, prefill_step, clear_after_prefill),
                                attention, probes, page_size, deferred, prompt - 1)
            for name, deferred in (("per_layer_release", False), ("per_forward_release", True))
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weight-bytes", type=int, required=True, help="Loaded tensor payload bytes")
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--prefill-step", type=int, default=512)
    parser.add_argument("--page-size", type=int, default=16384)
    parser.add_argument("--attention", choices=ATTENTION_PATHS, default="unknown",
                        help="Score behavior where no kernel probe is supplied")
    parser.add_argument("--clear-cache-after-prefill", action="store_true")
    parser.add_argument("--attention-probes", type=Path, help="Optional synthetic kernel measurements in JSON")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        probes = {}
        if args.attention_probes:
            from .mlx_peak_probe import load_probes

            probes = load_probes(json.loads(args.attention_probes.read_text()), config, args.batch)
        result = estimate(config, args.weight_bytes, prompt=args.prompt, output=args.output, batch=args.batch,
                          prefill_step=args.prefill_step, attention=args.attention, page_size=args.page_size,
                          clear_after_prefill=args.clear_cache_after_prefill, attention_probes=probes)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
