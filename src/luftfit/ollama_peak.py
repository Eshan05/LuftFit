"""Replay prefill allocations for native Ollama MLX text decoders."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .mlx_kv import CACHE_STEP, cache_capacity_after_update


PREFILL_STEP = 2048  # Ollama 0.40.19, mlxrunner/pipeline.go.
SCENARIOS = ("per_layer_release", "per_chunk_release")
CACHE_TYPES = {"full_attention", "sliding_attention", "conv"}


def _layout(config):
    count = config["num_hidden_layers"]
    family = config.get("model_type")
    if family == "lfm3":
        layers = config["layer_types"]
        # Ollama mlxrunner/model/lfm3 uses a per-head output gate in SDPA.
        gated = True
    elif family in ("llama", "qwen3"):
        # Both native runners use append-only KV and plain SDPA.
        layers = config.get("layer_types") or ["full_attention"] * count
        if set(layers) != {"full_attention"}:
            raise ValueError(f"The native {family} path requires full-attention layers")
        gated = False
    else:
        raise ValueError("The Ollama replay supports the native LFM3, Llama and Qwen3 text decoders")
    if not layers or len(layers) != count or set(layers) - CACHE_TYPES:
        raise ValueError("Expected one supported cache type per layer")
    return layers, gated


def _attention_geometry(config):
    heads = config["num_attention_heads"]
    kv_heads = config.get("num_key_value_heads") or heads
    if min(heads, kv_heads) < 1 or heads % kv_heads:
        raise ValueError("Expected positive attention dimensions and evenly grouped query heads")
    if config["model_type"] == "llama":
        # Native Ollama Llama derives head width instead of reading head_dim.
        dim, remainder = divmod(config["hidden_size"], heads)
        if remainder:
            raise ValueError("Llama hidden size must divide evenly across attention heads")
    else:
        dim = config["head_dim"]
    if dim < 1:
        raise ValueError("Attention head width must be positive")
    return heads, kv_heads, dim


def _next_cache(kind, old, offset, queries, kv_row, window, conv_tail):
    if kind == "full_attention":
        capacity = cache_capacity_after_update(old // kv_row, offset, queries)
        size = capacity * kv_row
        # appendKV concatenates the previous K/V and a zero extension.
        return size, size - old if old else 0, size > old
    if kind == "sliding_attention":
        if queries > 1:
            # RotatingKVCache.concat presents the prior window minus one row.
            return (min(offset, window - 1) + queries) * kv_row, 0, True
        rows = old // kv_row
        growth = min(CACHE_STEP, window - offset) if rows <= offset < window else 0
        capacity = min(window, rows + growth)
        padding = growth * kv_row if old else 0
        return capacity * kv_row, padding, capacity != rows
    # RecurrentCache replaces the detached depthwise convolution tail.
    return conv_tail + 4, 0, True  # A float32 scalar accompanies the conv state.


def estimate(config: dict, weight_bytes: int, *, prompt: int) -> dict:
    """Replay a cold, single-request, text-only BF16 activation layout."""
    config = config.get("text_config", config)
    layers, gated = _layout(config)
    kinds = Counter(layers)
    hidden_size = config["hidden_size"]
    intermediate_size = config["intermediate_size"]
    heads, kv_heads, head_dim = _attention_geometry(config)
    window = config["sliding_window"] if kinds["sliding_attention"] else 1
    conv_tail = (config["conv_L_cache"] - 1) * hidden_size * 2 if kinds["conv"] else 0
    if (min(hidden_size, intermediate_size, window, weight_bytes) < 1
            or conv_tail < 0 or not 2 <= prompt <= config["max_position_embeddings"]):
        raise ValueError("Invalid decoder geometry, loaded weight bytes, or prompt length")
    kv_row = 4 * kv_heads * head_dim
    cache = [0] * len(layers)
    resident = 0
    floor = weight_bytes
    peaks = {name: {"active_peak_bytes": weight_bytes} for name in SCENARIOS}

    def record(queries, end, layer, stage, retired, replaced, scratch):
        for name, overlap in zip(SCENARIOS, (replaced, retired + replaced)):
            total = weight_bytes + resident + overlap + scratch
            if total > peaks[name]["active_peak_bytes"]:
                peaks[name] = {"active_peak_bytes": total, "chunk_end_tokens": end,
                               "chunk_tokens": queries, "layer": layer, "stage": stage,
                               "cache_bytes": resident, "replaced_cache_bytes": overlap,
                               "temporary_tensor_bytes": scratch}

    # The runner evaluates the cache states one chunk at a time, with the
    # seed token left for generation. No prefill logits are evaluated.
    for offset in range(0, prompt - 1, PREFILL_STEP):
        queries = min(PREFILL_STEP, prompt - 1 - offset)
        end = offset + queries
        hidden = 2 * queries * hidden_size
        q_projection = 2 * queries * heads * head_dim
        kv_projection = queries * kv_row
        ffn = 2 * queries * intermediate_size
        retired = 0
        for index, kind in enumerate(layers):
            old = cache[index]
            new, padding, replaces = _next_cache(kind, old, offset, queries, kv_row, window, conv_tail)
            cache[index] = new
            resident += new - old
            replaced = old if replaces else 0
            last = index == len(layers) - 1

            if kind == "conv":
                # Residual, three-way projection, product and concatenated
                # input. The projection has finished reading the norm output.
                operator = 6 * hidden + conv_tail
            else:
                # Projected K/V and, unless only writing cache, Q. A native
                # causal/sliding SDPA emits Q-sized output without a score tensor.
                operator = 2 * hidden + kv_projection + (0 if last else q_projection)
            record(queries, end, index, "cache_update", retired, replaced, operator + padding)
            retired += replaced
            if not last:
                attention = 2 * hidden + (hidden if gated else 0) + 2 * q_projection
                # Residual and normalized input plus SwiGLU gate, up and product.
                mlp = 2 * hidden + 3 * ffn
                workspace = mlp if kind == "conv" else max(attention, mlp)
                record(queries, end, index, "block", retired, 0, workspace)
        floor = max(floor, weight_bytes + resident)

    return {"runtime": "Ollama 0.40.19 native MLX", "model_type": config["model_type"], "prompt_tokens": prompt,
            "prefill_step": PREFILL_STEP, "weight_bytes": weight_bytes,
            "layers_by_cache": dict(kinds), "weights_plus_cache_peak_bytes": floor,
            "scenarios": peaks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weight-bytes", type=int, required=True, help="Loaded tensor payload bytes")
    parser.add_argument("--prompt", type=int, required=True)
    args = parser.parse_args()
    try:
        result = estimate(json.loads(args.config.read_text()), args.weight_bytes, prompt=args.prompt)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
