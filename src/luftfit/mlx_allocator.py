"""Replay dense BatchKVCache storage at the MLX-LM prefill/decode boundary."""

import argparse
from bisect import bisect_left, insort
import json
from pathlib import Path

from .mlx_kv import CACHE_STEP, DTYPES, KVLayout, cache_capacity_after_update
from .spec import DTYPE_BYTES


class MetalBufferPool:
    """Size-matched reuse below the Metal allocator's pressure and pool limits."""

    def __init__(self, page_size: int):
        if page_size < 1:
            raise ValueError("Page size must be positive")
        self.page_size = page_size
        self._ready: list[int] = []
        self.live_bytes = 0
        self.reusable_bytes = 0
        self.released_bytes = 0
        self.peak_live_bytes = 0
        self.peak_managed_bytes = 0

    def allocate(self, size: int) -> int:
        if size < 1:
            raise ValueError("Allocation size must be positive")
        if size > self.page_size:
            size = ((size + self.page_size - 1) // self.page_size) * self.page_size
        index = bisect_left(self._ready, size)
        if index < len(self._ready) and self._ready[index] < min(2 * size, size + 2 * self.page_size):
            size = self._ready.pop(index)
            self.reusable_bytes -= size
        self.live_bytes += size
        self.peak_live_bytes = max(self.peak_live_bytes, self.live_bytes)
        self.peak_managed_bytes = max(self.peak_managed_bytes, self.live_bytes + self.reusable_bytes)
        return size

    def recycle(self, size: int) -> None:
        self.live_bytes -= size
        self.reusable_bytes += size
        insort(self._ready, size)

    def clear(self) -> None:
        self.released_bytes += self.reusable_bytes
        self.reusable_bytes = 0
        self._ready.clear()

    def reset_peaks(self) -> None:
        self.peak_live_bytes = self.live_bytes
        self.peak_managed_bytes = self.live_bytes + self.reusable_bytes

    def snapshot(self) -> dict:
        return {
            "live_kv_bytes": self.live_bytes,
            "reusable_kv_bytes": self.reusable_bytes,
            "released_kv_bytes": self.released_bytes,
            "peak_live_kv_bytes": self.peak_live_bytes,
        }


def replay(config: dict, *, prompt: int, batch: int = 1, prefill_step: int = 512,
           dtype: str = "bfloat16", page_size: int = 16384) -> dict:
    """Replay the prompt split, first forward and lookahead under two lifetime schedules."""
    if prompt < 2 or min(batch, prefill_step) < 1 or dtype not in DTYPES:
        raise ValueError("Expected at least two prompt tokens, positive batch and step, and a floating-point dtype")
    layout = KVLayout.from_config(config)
    text_config = config.get("text_config", config)
    if layout.layers != text_config["num_hidden_layers"]:
        raise ValueError("The replay requires full-attention layers with standard BatchKVCache storage")
    row_bytes = layout.kv_heads * layout.head_dim * batch * DTYPE_BYTES[dtype]
    buffers = 2 * layout.layers
    offset = capacity = 0
    while offset < prompt - 1:
        tokens = min(prefill_step, prompt - 1 - offset)
        capacity = cache_capacity_after_update(capacity, offset, tokens)
        offset += tokens
    first = cache_capacity_after_update(capacity, offset, 1)
    second = cache_capacity_after_update(first, offset + 1, 1)

    schedules = {}
    for name, width in (("per_buffer_release", 1), ("whole_cache_release", buffers)):
        pool = MetalBufferPool(page_size)
        cache = [pool.allocate(capacity * row_bytes) for _ in range(buffers)]
        after_prompt = pool.snapshot()
        for stage, previous, current in (
            ("prime", capacity, first),
            ("lookahead", first, second),
        ):
            grows = current > previous
            for start in range(0, buffers, width):
                sources = cache[start:start + width]
                outputs = []
                ready = []
                for original in sources:
                    gathered = pool.allocate(previous * row_bytes) if stage == "prime" else original
                    if grows:
                        pad = pool.allocate(CACHE_STEP * row_bytes)
                        outputs.append(pool.allocate(current * row_bytes))
                        ready.extend((gathered, pad))
                    else:
                        outputs.append(gathered)
                    if stage == "prime":
                        ready.append(original)
                cache[start:start + width] = outputs
                for size in ready:
                    pool.recycle(size)
            if stage == "prime":
                after_prime = pool.snapshot()
        default = pool.snapshot()
        pool.clear()
        schedules[name] = {
            "after_last_prefill_clear": after_prompt,
            "after_priming_forward": after_prime,
            "decode_entry_default": default,
            "decode_entry_clear": pool.snapshot(),
        }
    return {
        "prompt_tokens": prompt, "batch": batch, "prefill_step": prefill_step, "dtype": dtype,
        "page_size": page_size, "kv_buffers": buffers,
        "capacity_rows": {"after_prompt_chunks": capacity, "after_prime": first, "after_lookahead": second},
        "schedules": schedules,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--prefill-step", type=int, default=512)
    parser.add_argument("--dtype", choices=DTYPES, default="bfloat16")
    parser.add_argument("--page-size", type=int, default=16384)
    args = parser.parse_args()
    try:
        result = replay(json.loads(args.config.read_text()), prompt=args.prompt, batch=args.batch,
                        prefill_step=args.prefill_step, dtype=args.dtype, page_size=args.page_size)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
