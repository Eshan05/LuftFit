"""Measure scratch memory for a synthetic MLX attention call."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

from .mlx_peak import _layout
from .mlx_prefill import attention_graph_path


def signature(config: dict, batch: int) -> dict:
    _, layout = _layout(config)
    return {"batch": batch, "query_heads": layout.query_heads,
            "kv_heads": layout.kv_heads, "head_dim": layout.head_dim, "dtype": "bfloat16"}


def load_probes(data: dict, config: dict, batch: int) -> dict[tuple[int, int], int]:
    if data["signature"] != signature(config, batch):
        raise ValueError("The attention probe must match the batch and attention geometry")
    if data["mlx"] != "0.32.5":
        raise ValueError("Expected a profile captured with MLX 0.32.5")
    result = {}
    for row in data["probes"]:
        queries, keys, size = row["queries"], row["keys"], row["scratch_bytes"]
        if not 1 <= queries <= keys or size <= 0 or (queries, keys) in result:
            raise ValueError("Invalid or duplicated shape in the attention profile")
        result[queries, keys] = size
    return result


def probe(config: dict, batch: int, shapes: list[tuple[int, int]], budget_bytes: int) -> dict:
    import mlx.core as mx
    from mlx_lm.models.base import create_causal_mask

    contract = signature(config, batch)
    heads, kv_heads, dim = (contract[key] for key in ("query_heads", "kv_heads", "head_dim"))
    if batch < 1 or budget_bytes < 1 or not shapes or any(not 1 <= q <= k for q, k in shapes):
        raise ValueError("Expected positive dimensions, a nonempty shape list and a positive probe budget")
    mx.set_default_device(mx.gpu)
    measurements = []
    for queries, keys in sorted(set(shapes)):
        shape = (batch, kv_heads, keys, dim)
        q = mx.full((batch, heads, queries, dim), 0.1, dtype=mx.bfloat16)
        k = mx.full(shape, 0.2, dtype=mx.bfloat16)
        v = mx.full(shape, 0.3, dtype=mx.bfloat16)
        mask = create_causal_mask(queries, offset=keys - queries,
                                  left_padding=mx.zeros((batch,), dtype=mx.int32))
        # Inspect the lazy graph before allocating these tensors.
        result = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim ** -0.5, mask=mask)
        path = attention_graph_path(result)
        score = 0 if path == "fused" else 2 * batch * heads * queries * keys
        planned = 2 * (q.nbytes + k.nbytes + v.nbytes + mask.nbytes) + 3 * score
        if planned > budget_bytes:
            raise ValueError(f"Probe {queries} × {keys} exceeds the planned tensor budget")
        mx.eval(q, k, v, mask)
        mx.synchronize()
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        mx.eval(result)
        mx.synchronize()
        scratch = mx.get_peak_memory() - before
        if scratch < result.nbytes:
            raise RuntimeError("Probe did not retain the attention output")
        measurements.append({"queries": queries, "keys": keys, "path": path,
                             "output_bytes": result.nbytes, "scratch_bytes": scratch})
        del result, q, k, v, mask
    return {"mlx": version("mlx"), "architecture": mx.device_info()["architecture"],
            "signature": contract, "probes": measurements}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--shape", nargs=2, type=int, metavar=("QUERIES", "KEYS"), action="append", required=True)
    parser.add_argument("--budget-mib", type=int, default=256, help="Limit on planned probe tensors")
    args = parser.parse_args()
    try:
        result = probe(json.loads(args.config.read_text()), args.batch,
                       [tuple(shape) for shape in args.shape], args.budget_mib * 2**20)
    except (OSError, KeyError, TypeError, ValueError, ImportError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
