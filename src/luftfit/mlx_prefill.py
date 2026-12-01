"""Estimate the full-attention score allocation for chunked MLX prefill."""

import argparse
from importlib.metadata import version
from io import StringIO
import json
import math
from pathlib import Path
from typing import Iterator

from .spec import DTYPE_BYTES


SCORE_DTYPES = ("bfloat16", "float16", "float32")
ATTENTION_PATHS = ("unknown", "fused", "materialized")


def score_shapes(prefill_tokens: int, step: int) -> Iterator[tuple[int, int]]:
    """Yield (queries, keys) in descending order of dense score size."""
    _, tail = divmod(prefill_tokens, step)
    for end in range(prefill_tokens - tail, 0, -step):
        if tail * prefill_tokens > step * end:
            yield tail, prefill_tokens
            tail = 0
        yield step, end
    if tail:
        yield tail, prefill_tokens


def estimate(query_heads: int, prefill_tokens: int, *, batch: int = 1,
             prefill_step: int | None = None, score_dtype: str | None = None,
             attention: str = "unknown", live_weight_bytes: int = 0,
             allocator_budget_bytes: int | None = None, total_memory_bytes: int | None = None) -> dict:
    """Account for one dense score tensor with a known runtime path.

    The attention path describes the call with the largest score shape. The
    budget applies to peak MLX active allocations. Any supplied weight bytes
    must remain live during attention. The rest of the model's buffers,
    allocator pool, and process footprint are outside this calculation. Total
    memory provides a gross capacity check.
    """
    if min(query_heads, prefill_tokens, batch) < 1 or (prefill_step is not None and prefill_step < 1):
        raise ValueError("Heads, token count, batch and any supplied step must be positive")
    if live_weight_bytes < 0 or (allocator_budget_bytes is not None and allocator_budget_bytes < 1):
        raise ValueError("Weight bytes must be nonnegative and any supplied budget must be positive")
    if attention not in ATTENTION_PATHS or (score_dtype is not None and score_dtype not in SCORE_DTYPES):
        raise ValueError("Unsupported attention path or score dtype")
    if total_memory_bytes is not None:
        if allocator_budget_bytes is not None:
            raise ValueError("Use either total memory or an explicit allocator budget")
        if total_memory_bytes < 1:
            raise ValueError("Total memory must be positive")

    shape = None
    possible_score_bytes = None
    if prefill_step is not None:
        queries, keys = next(score_shapes(prefill_tokens, prefill_step))
        shape = [batch, query_heads, queries, keys]
        if score_dtype is not None:
            possible_score_bytes = batch * query_heads * queries * keys * DTYPE_BYTES[score_dtype]

    score_bytes = None
    if attention == "fused" and possible_score_bytes is not None:
        score_bytes = 0
    elif attention == "materialized":
        score_bytes = possible_score_bytes

    report = {
        "prefill_tokens": prefill_tokens,
        "prefill_step": prefill_step,
        "score_dtype": score_dtype,
        "largest_full_attention_score_shape": shape,
        "one_score_bytes_if_materialized": possible_score_bytes,
        "live_weight_bytes": live_weight_bytes,
        "allocator_budget_bytes": allocator_budget_bytes,
    }
    if total_memory_bytes is not None:
        report["total_memory_bytes"] = total_memory_bytes
    return with_score(report, attention, score_bytes, shape if score_bytes else None)


def with_score(report: dict, attention: str, score_bytes: int | None, shape: list[int] | None) -> dict:
    lower_bound = report["live_weight_bytes"] + (score_bytes or 0)
    budget = report.get("total_memory_bytes", report["allocator_budget_bytes"])
    return report | {
        "attention": attention,
        "modeled_full_attention_score_shape": shape,
        "modeled_score_bytes": score_bytes,
        "mlx_active_peak_lower_bound_bytes": lower_bound,
        "fit": "exceeds_budget" if budget is not None and lower_bound > budget else "undetermined",
    }


def attention_graph_path(output) -> str:
    """Classify native MLX attention by inspecting the unevaluated output graph."""
    import mlx.core as mx

    dot = StringIO()
    mx.export_to_dot(dot, output)
    graph = dot.getvalue()
    if 'label ="ScaledDotProductAttention"' in graph:
        return "fused"
    if 'label ="Matmul"' in graph and 'label ="Softmax"' in graph:
        return "materialized"
    return "unknown"


def local_attention_graph(shape: list[int], kv_heads: int, head_dim: int, dtype: str) -> dict:
    """Inspect native full attention with causal masking, without evaluating it."""
    import mlx.core as mx

    batch, heads, queries, keys = shape
    if min(kv_heads, head_dim) < 1 or heads % kv_heads:
        raise ValueError("Head dimension must be positive and KV heads must divide query heads")
    if not mx.metal.is_available():
        raise ValueError("Local attention graph inspection requires an MLX Metal device")
    q = mx.zeros((batch, heads, queries, head_dim), dtype=getattr(mx, dtype))
    k = mx.zeros((batch, kv_heads, keys, head_dim), dtype=q.dtype)
    v = mx.zeros(k.shape, dtype=q.dtype)
    output = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim ** -0.5,
                                                 mask="causal", stream=mx.gpu)
    return {
        "path": attention_graph_path(output),
        "mlx": version("mlx"),
        "architecture": mx.device_info()["architecture"],
        "mask": "causal",
        "kv_heads": kv_heads,
        "head_dim": head_dim,
    }


def inspect_chunk_graphs(report: dict, kv_heads: int, head_dim: int) -> dict:
    """Find the largest observed materialized score, or check every chunk for fusion."""
    batch, heads, _, _ = report["largest_full_attention_score_shape"]
    dtype = report["score_dtype"]
    tokens, step = report["prefill_tokens"], report["prefill_step"]
    unknown = False
    for checked, (queries, keys) in enumerate(score_shapes(tokens, step), 1):
        shape = [batch, heads, queries, keys]
        graph = local_attention_graph(shape, kv_heads, head_dim, dtype)
        if graph["path"] == "materialized":
            size = batch * heads * queries * keys * DTYPE_BYTES[dtype]
            return with_score(report, "materialized", size, shape) | {
                "local_attention_graph": graph | {"chunks_checked": checked, "unknown_larger_chunk": unknown},
            }
        unknown |= graph["path"] == "unknown"
    path = "unknown" if unknown else "fused"
    evidence = graph | {"path": path, "chunks_checked": checked}
    return with_score(report, path, None if unknown else 0, None) | {"local_attention_graph": evidence}


def gib_to_bytes(value: str) -> int:
    size = float(value) * (1 << 30)
    if not math.isfinite(size) or size < 0:
        raise argparse.ArgumentTypeError("Memory in GiB must be finite and nonnegative")
    return int(size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True,
                        help="Local model config JSON for a workload with full attention")
    parser.add_argument("--prefill-tokens", type=int, required=True,
                        help="Tokens processed by the chunked prefill, excluding generation priming")
    parser.add_argument("--batch", type=int, default=1, help="Equal-length requests in the same chunk")
    parser.add_argument("--prefill-step", type=int, help="Runtime chunk limit in tokens")
    parser.add_argument("--score-dtype", choices=SCORE_DTYPES, help="Dtype of the dense score tensor")
    parser.add_argument("--attention", choices=(*ATTENTION_PATHS, "auto"), default="unknown",
                        help="Score behavior at the reported shape, or inspect a local causal MLX graph")
    parser.add_argument("--live-weight-bytes", type=int, default=0,
                        help="Weight bytes known to be live in MLX during attention")
    parser.add_argument("--allocator-budget-bytes", type=int, help="Budget for MLX active allocations")
    parser.add_argument("--total-memory-gib", type=gib_to_bytes,
                        help="Total capacity of the memory pool used by the workload")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        text_config = config.get("text_config", config)
        kinds = text_config.get("layer_types")
        if kinds is not None and "full_attention" not in kinds:
            raise ValueError("The config describes no full-attention layer")
        heads = text_config["num_attention_heads"]
        if type(heads) is not int:
            raise ValueError("num_attention_heads must be an integer")
        inputs = dict(batch=args.batch, prefill_step=args.prefill_step, score_dtype=args.score_dtype,
                      live_weight_bytes=args.live_weight_bytes, allocator_budget_bytes=args.allocator_budget_bytes,
                      total_memory_bytes=args.total_memory_gib)
        attention = "unknown" if args.attention == "auto" else args.attention
        result = estimate(heads, args.prefill_tokens, attention=attention, **inputs)
        if args.attention == "auto" and args.prefill_step is not None and args.score_dtype is not None:
            head_dim = text_config.get("global_head_dim") or text_config.get("head_dim")
            if head_dim is None:
                width = text_config.get("hidden_size")
                if type(width) is not int or width % heads:
                    raise ValueError("Pass config metadata with a head dimension or divisible hidden size")
                head_dim = width // heads
            kv_heads = (text_config.get("num_global_key_value_heads") if text_config.get("attention_k_eq_v")
                        else None) or text_config.get("num_key_value_heads", heads)
            result = inspect_chunk_graphs(result, kv_heads, head_dim)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
