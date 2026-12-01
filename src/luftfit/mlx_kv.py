"""Estimate stock MLX-LM affine KV cache storage from model metadata."""

import argparse
from dataclasses import dataclass
from itertools import chain, repeat
import json
from pathlib import Path

from .spec import DTYPE_BYTES


DTYPES = ("bfloat16", "float16", "float32")
AFFINE_BITS = (1, 2, 3, 4, 5, 6, 8)
GROUP_SIZES = (32, 64, 128)
CACHE_STEP = 256  # KVCache and QuantizedKVCache in MLX-LM 0.32.2.


def cache_capacity_after_update(capacity: int, offset: int, tokens: int) -> int:
    if offset + tokens <= capacity:
        return capacity
    # MLX-LM trims the previous buffer only at a nonaligned offset.
    retained = offset if offset % CACHE_STEP else capacity
    return retained + ((tokens + CACHE_STEP - 1) // CACHE_STEP) * CACHE_STEP


@dataclass(frozen=True)
class KVLayout:
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, config: dict) -> "KVLayout":
        config = config.get("text_config", config)
        layers = config["num_hidden_layers"]
        kinds = config.get("layer_types")
        if config.get("num_kv_shared_layers") or config.get("kv_lora_rank"):
            raise ValueError("Shared KV storage and latent-attention caches are outside this estimate")
        if kinds is not None:
            if len(kinds) != layers or set(kinds) - {"full_attention", "linear_attention"}:
                raise ValueError("Expected one full_attention or linear_attention entry per layer")
            layers = kinds.count("full_attention")
        elif (config.get("full_attention_interval", 1) != 1
              or (config.get("sliding_window") and config.get("use_sliding_window", True))):
            raise ValueError("This cache layout needs explicit full_attention and linear_attention layer types")

        heads = config["num_attention_heads"]
        kv_heads = config.get("num_key_value_heads")
        if kv_heads is None:
            kv_heads = heads
        if min(layers, heads, kv_heads) < 1 or heads % kv_heads:
            raise ValueError("Expected positive full-attention dimensions and evenly grouped query heads")
        dim = config.get("head_dim")
        if dim is None:
            dim, remainder = divmod(config["hidden_size"], heads)
            if remainder:
                raise ValueError("Hidden size must divide evenly across query heads")
        if dim < 1 or any(config.get(key) not in (None, dim)
                          for key in ("global_head_dim", "k_head_dim", "v_head_dim")):
            raise ValueError("Expected one positive head dimension for full-attention queries, keys and values")
        return cls(layers, heads, kv_heads, dim)


def estimate(config: dict, *, prompt: int, output: int = 0, bits: int = 4, group_size: int = 64,
             dtype: str = "bfloat16", quantized_kv_start: int = 5000, prefill_step: int = 2048) -> dict:
    """Replay full-attention cache capacities for one cold, non-speculative request."""
    if min(prompt, prefill_step) < 1 or min(output, quantized_kv_start) < 0:
        raise ValueError("Prompt and prefill step must be positive. Output and quantization start must be nonnegative")
    if bits not in AFFINE_BITS or group_size not in GROUP_SIZES or dtype not in DTYPES:
        raise ValueError("Unsupported affine KV bits, group size or dtype")
    layout = KVLayout.from_config(config)
    if layout.head_dim % group_size:
        raise ValueError("Head dimension must be divisible by the KV group size")

    scalar_bytes = DTYPE_BYTES[dtype]
    groups = layout.head_dim // group_size
    packed_bytes = layout.head_dim * bits // 8
    all_heads = 2 * layout.layers * layout.kv_heads  # Separate key and value caches.
    plain_row_bytes = all_heads * layout.head_dim * scalar_bytes
    quantized_row_bytes = all_heads * (packed_bytes + 2 * groups * scalar_bytes)

    # generate_step reserves the last prompt token for priming and then feeds one token per decode step.
    full_chunks, tail = divmod(prompt - 1, prefill_step)
    prefill = chain(repeat(prefill_step, full_chunks), (tail,) if tail else (), (1,))
    offset = capacity = 0
    conversion = None
    phases = {}
    for phase, updates in (("prefill", prefill), ("decode", repeat(1, output))):
        peak_cache_bytes = capacity * (plain_row_bytes if conversion is None else quantized_row_bytes)
        largest_score = None
        for queries in updates:
            end = offset + queries
            capacity = cache_capacity_after_update(capacity, offset, queries)
            if conversion is not None:
                score_bytes = layout.query_heads * queries * end * scalar_bytes
                if largest_score is None or score_bytes > largest_score["bytes"]:
                    largest_score = {"query_tokens": queries, "key_tokens": end, "bytes": score_bytes}
                peak_cache_bytes = max(peak_cache_bytes, capacity * quantized_row_bytes)
            else:
                plain_bytes = capacity * plain_row_bytes
                peak_cache_bytes = max(peak_cache_bytes, plain_bytes)
                if end >= quantized_kv_start:
                    quantized_bytes = capacity * quantized_row_bytes
                    conversion = {"after_tokens": end, "phase": phase, "plain_cache_bytes": plain_bytes,
                                  "quantized_cache_bytes": quantized_bytes}
                    peak_cache_bytes = max(peak_cache_bytes, quantized_bytes)
            offset = end
        phases[phase] = {
            "cache_tokens_reserved": capacity,
            "full_attention_kv_bytes": capacity * (plain_row_bytes if conversion is None else quantized_row_bytes),
            "unquantized_full_attention_kv_bytes": capacity * plain_row_bytes,
            "peak_cache_storage_bytes": peak_cache_bytes,
            "largest_quantized_score": largest_score,
        }
    return {
        "model": "mlx-lm 0.32.2 KVCache / QuantizedKVCache",
        "prompt_tokens": prompt, "output_tokens": output, "prefill_step": prefill_step,
        "full_attention_layers": layout.layers, "kv_dtype": dtype, "kv_bits": bits,
        "kv_group_size": group_size, "quantized_kv_start": quantized_kv_start,
        "unquantized_bytes_per_token": plain_row_bytes,
        "quantized_bytes_per_token": quantized_row_bytes,
        "conversion": conversion, **phases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Model config.json")
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--output", type=int, default=0)
    parser.add_argument("--prefill-step", type=int, default=2048)
    parser.add_argument("--dtype", choices=DTYPES, default="bfloat16", help="Unquantized K/V and query dtype")
    parser.add_argument("--kv-bits", type=int, choices=AFFINE_BITS, default=4)
    parser.add_argument("--kv-group-size", type=int, choices=GROUP_SIZES, default=64)
    parser.add_argument("--quantized-kv-start", type=int, default=5000)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        result = estimate(config, prompt=args.prompt, output=args.output, bits=args.kv_bits,
                          group_size=args.kv_group_size, dtype=args.dtype,
                          quantized_kv_start=args.quantized_kv_start, prefill_step=args.prefill_step)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
