"""Replay a captured native Qwen3 allocation plan from checkpoint metadata."""

import argparse
from collections import Counter
import json
from math import prod
from pathlib import Path

from fit_plan import aligned, kv_stride, mode, variables


CONFIG = {
    "model_type": "qwen3", "num_hidden_layers": 8, "head_dim": 128,
    "num_attention_heads": 8, "num_key_value_heads": 2, "vocab_size": 8192,
    "tie_word_embeddings": True, "max_position_embeddings": 8192,
}
PROJECTIONS = {
    "down_proj": "mxfp8", "gate_proj": "nvfp4", "up_proj": "nvfp4",
    "k_proj": "mxfp8", "o_proj": "nvfp4", "q_proj": "nvfp4", "v_proj": "mxfp8",
}


def physical_sizes(rules, features):
    sizes = []
    for index, options in enumerate(rules):
        choices = {aligned(coefficient * prod(features[key] for key in factors))
                   for coefficient, factors in options}
        if len(choices) != 1:
            raise ValueError(f"Ambiguous allocation {index} for this geometry")
        sizes.append(choices.pop())
    return sizes


def timeline_peak(initial, sizes, releases, external, old_cache_bytes):
    freed = Counter()
    for size, release in zip(sizes, releases):
        if release is not None:
            freed[release] += size
    for release in external:
        freed[release] += old_cache_bytes
    memory = initial - freed[0]
    peak = initial
    for step, size in enumerate(sizes, start=1):
        memory += size
        peak = max(peak, memory)
        memory -= freed[step]
    return peak


def estimate(plan, metadata, prompt):
    config = metadata["config"]
    if any(config.get(name) != expected for name, expected in CONFIG.items()):
        raise ValueError("The captured plans cover one Qwen3 cache and attention geometry")
    if metadata["projections"] != PROJECTIONS:
        raise ValueError("The projection storage modes must match the calibrated NVFP4 checkpoint")
    hidden, ffn = config["hidden_size"], config["intermediate_size"]
    if not 768 <= hidden <= 1024 or hidden % 128 or not 2048 <= ffn <= 2560 or ffn % 256:
        raise ValueError("Model widths fall outside the calibrated range or alignment")
    if not 2049 <= prompt <= 8192:
        raise ValueError("Prompt falls outside the calibrated context range")
    chunks = []
    for offset in range(0, prompt - 1, 2048):
        queries = min(2048, prompt - 1 - offset)
        kind = mode(offset, queries)
        if kind == "short" and plan.get("short_shape_keys"):
            kind = f"short-{offset}-{queries}"
        sample = plan["chunk_modes"].get(kind)
        if sample is None or not sample["kernel_sequences_sha256"]:
            raise ValueError(f"No kernel-verified allocation plan for offset {offset}, queries {queries}")
        sizes = physical_sizes(sample["requests"], variables(offset, queries, config))
        prior_cache = kv_stride(config) * offset
        initial = metadata["aligned_weight_bytes"] + plan["entry_auxiliary_bytes"]
        initial += prior_cache * 2 * config["num_hidden_layers"]
        candidates = [timeline_peak(initial, sizes, frees, external, prior_cache)
                      for frees, external in sample["schedules"]]
        chunks.append({
            "offset": offset, "queries": queries, "mode": kind,
            "lower_observed_schedule": min(candidates),
            "upper_observed_schedule": max(candidates) + sample["small_bytes"],
        })
    return {
        "peak_bytes": max(chunk["upper_observed_schedule"] for chunk in chunks),
        "lower_schedule_peak_bytes": max(chunk["lower_observed_schedule"] for chunk in chunks),
        "chunks": chunks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True,
                        help="Checkpoint metadata or a frozen forecast containing holdout metadata")
    parser.add_argument("--prompt", type=int, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    metadata = json.loads(args.metadata.read_bytes())
    try:
        result = estimate(plan, metadata.get("holdout", metadata), args.prompt)
    except ValueError as error:
        result = {"peak_bytes": None, "unsupported": str(error)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
