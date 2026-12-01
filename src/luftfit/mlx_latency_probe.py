"""Time a synthetic MLX projection and attention call from checkpoint metadata."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from .mlx_kv import AFFINE_BITS, DTYPES, GROUP_SIZES, KVLayout
from .spec import DTYPE_BYTES


def make_plan(raw, queries, keys, dtype=None, kv_bits=None, kv_group_size=64):
    config = raw.get("text_config", raw)
    dtype = dtype or config.get("dtype") or config.get("torch_dtype") or raw.get("dtype") or raw.get("torch_dtype")
    if dtype not in DTYPES:
        raise ValueError("Set --dtype when the checkpoint metadata lacks a supported floating-point dtype")
    if not 1 <= queries <= keys or (config.get("max_position_embeddings") or keys) < keys:
        raise ValueError("Expected 1 <= query tokens <= key tokens within the checkpoint context")
    layout = KVLayout.from_config(config)
    hidden, intermediate = config["hidden_size"], config["intermediate_size"]
    if min(hidden, intermediate) < 1:
        raise ValueError("Projection dimensions must be positive")

    quantization = raw.get("quantization", config.get("quantization"))
    weight = None
    if quantization is None and (raw.get("quantization_config") or config.get("quantization_config")):
        raise ValueError("The projection probe needs native MLX quantization metadata for packed weights")
    if quantization is not None:
        if not isinstance(quantization, dict):
            raise ValueError("Expected a native MLX quantization object")
        if raw.get("quantize_input") or config.get("quantize_input") or quantization.get("quantize_input"):
            raise ValueError("The projection probe supports weight-only quantization")
        weight = {"mode": quantization.get("mode", "affine"),
                  "bits": quantization["bits"], "group_size": quantization["group_size"]}
        if weight["group_size"] < 1 or hidden % weight["group_size"]:
            raise ValueError("Hidden size must be divisible by the projection quantization group size")

    kv = None
    if kv_bits is not None:
        if kv_bits not in AFFINE_BITS or kv_group_size not in GROUP_SIZES or layout.head_dim % kv_group_size:
            raise ValueError("Expected supported affine KV bits and a group size dividing the head dimension")
        kv = {"bits": kv_bits, "group_size": kv_group_size}

    scalar = DTYPE_BYTES[dtype]
    # Budget synthetic inputs, outputs and a conservative allowance for score buffers.
    projection_bytes = scalar * (hidden * intermediate * (1 if weight is None else 2)
                                 + queries * (hidden + intermediate))
    attention_bytes = (scalar * layout.head_dim * (2 * queries * layout.query_heads
                       + 2 * keys * layout.kv_heads * (1 if kv is None else 2))
                       + 16 * layout.query_heads * queries * keys)
    return {
        "dtype": dtype, "weight_quantization": weight, "kv_quantization": kv,
        "hidden_size": hidden, "intermediate_size": intermediate, "attention": asdict(layout),
        "query_tokens": queries, "key_tokens": keys,
        "planned_tensor_bytes": max(projection_bytes, attention_bytes),
    }


def time_operation(mx, operation, samples):
    mx.eval(operation())
    mx.synchronize()
    timings = []
    for _ in range(samples):
        start = perf_counter()
        mx.eval(operation())
        mx.synchronize()
        timings.append(1000 * (perf_counter() - start))
    return {"median_ms": median(timings), "samples_ms": timings}


def time_projection(mx, plan, dtype, samples):
    hidden, intermediate = plan["hidden_size"], plan["intermediate_size"]
    x = mx.random.normal((plan["query_tokens"], hidden), dtype=dtype)
    w = mx.random.normal((intermediate, hidden), dtype=dtype)
    quantization = plan["weight_quantization"]
    if quantization is None:
        return time_operation(mx, lambda: x @ w.T, samples)
    packed = mx.quantize(w, **quantization)
    return time_operation(mx, lambda: mx.quantized_matmul(x, *packed, **quantization), samples)


def time_attention(mx, plan, dtype, samples):
    from mlx_lm.models.base import quantized_scaled_dot_product_attention

    layout = plan["attention"]
    dim = layout["head_dim"]
    q = mx.random.normal((1, layout["query_heads"], plan["query_tokens"], dim), dtype=dtype)
    kv_shape = (1, layout["kv_heads"], plan["key_tokens"], dim)
    k, v = (mx.random.normal(kv_shape, dtype=dtype) for _ in range(2))
    scale = dim ** -0.5
    quantization = plan["kv_quantization"]
    if quantization is None:
        return time_operation(mx, lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal"),
                              samples)
    packed_k, packed_v = mx.quantize(k, **quantization), mx.quantize(v, **quantization)
    return time_operation(mx, lambda: quantized_scaled_dot_product_attention(
        q, packed_k, packed_v, scale=scale, mask="causal", **quantization), samples)


def probe(plan, samples, budget_bytes):
    if samples < 1 or budget_bytes < 1:
        raise ValueError("Sample count and probe budget must be positive")
    if plan["planned_tensor_bytes"] > budget_bytes:
        raise ValueError("The synthetic operators exceed the planned tensor budget")

    import mlx.core as mx

    if not mx.metal.is_available():
        raise ValueError("Latency probes require MLX on Apple silicon")
    mx.set_default_device(mx.gpu)
    dtype = getattr(mx, plan["dtype"])
    projection = time_projection(mx, plan, dtype, samples)
    mx.clear_cache()
    attention = time_attention(mx, plan, dtype, samples)
    return {
        "device": mx.device_info()["device_name"], "mlx": version("mlx"), "mlx_lm": version("mlx-lm"),
        "plan": plan, "projection": projection, "attention": attention,
    }


def parse_shape(value):
    try:
        queries, keys = map(int, value.split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use QUERYxKEY tokens for a shape") from error
    return queries, keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Local checkpoint metadata (config.json)")
    parser.add_argument("--query-tokens", type=int)
    parser.add_argument("--key-tokens", type=int)
    parser.add_argument("--shape", type=parse_shape, action="append", help="Repeat QUERYxKEY shapes in one MLX process")
    parser.add_argument("--dtype", choices=DTYPES, help="Override the floating-point dtype in metadata")
    parser.add_argument("--kv-bits", type=int, choices=AFFINE_BITS)
    parser.add_argument("--kv-group-size", type=int, choices=GROUP_SIZES, default=64)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--budget-mib", type=int, default=256, help="Limit on planned synthetic tensors")
    args = parser.parse_args()
    if args.shape:
        if args.query_tokens is not None or args.key_tokens is not None:
            parser.error("Use repeated --shape or the single query/key pair")
    elif args.query_tokens is None or args.key_tokens is None:
        parser.error("Supply both query and key token counts")
    try:
        raw = json.loads(args.config.read_bytes())
        results = []
        for queries, keys in args.shape or [(args.query_tokens, args.key_tokens)]:
            plan = make_plan(raw, queries, keys, args.dtype, args.kv_bits, args.kv_group_size)
            results.append(probe(plan, args.samples, args.budget_mib * 2**20))
        print(json.dumps({"probes": results} if args.shape else results[0], indent=2))
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
