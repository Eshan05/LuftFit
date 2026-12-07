"""Shortlist MLX-LM settings from metadata, then optionally verify only those settings."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
from pathlib import Path

from . import mlx_peak
from .mlx_configurations import (
    MIB, Case, check_checkpoint, load_variants, measure_case, summarize_trials, validate_cases, weight_and_kv,
)
from .spec import DTYPE_BYTES


AXES = {
    "variant": None,
    "prompt": None,
    "output": 128,
    "batch": 1,
    "prefill_step": 2048,
    "kv_bits": None,
    "clear_cache_after_prefill": False,
}
MINIMUMS = {"min_prompt", "min_output", "min_batch", "min_quality"}


@dataclass(frozen=True)
class Candidate:
    case: Case
    resident_bytes: int
    memory_priority_bytes: int | None
    memory_evidence: str
    prefill_traffic_bytes: int | None
    decode_traffic_per_request_bytes: int | None
    quality_score: float | None
    decode_memory_priority_bytes: int | None = None

    @property
    def precision(self):
        return self.case.variant, self.case.kv_bits


def enumerate_cases(manifest, directory):
    defaults = manifest.get("defaults", {})
    search = manifest["search"]
    limits = manifest.get("requirements", {})
    unknown = (search.keys() - AXES.keys()) | (limits.keys() - MINIMUMS)
    if unknown:
        raise ValueError(f"Unknown search axes or constraints: {sorted(unknown)}")
    for field in ("prompt", "output", "batch"):
        if type(limits.get(f"min_{field}", 1)) is not int or limits.get(f"min_{field}", 1) < 1:
            raise ValueError(f"min_{field} must be a positive integer")
    if "min_quality" in limits and not math.isfinite(limits["min_quality"]):
        raise ValueError("Minimum quality must be finite")
    choices = []
    for axis, default in AXES.items():
        fallback = list(manifest["variants"]) if axis == "variant" and axis not in defaults else [defaults.get(axis, default)]
        options = search.get(axis, fallback)
        if not isinstance(options, list) or not options or len(options) != len(set(options)):
            raise ValueError(f"{axis}: provide a nonempty list of distinct choices")
        choices.append(options)
    variants = load_variants(manifest, directory)
    rejected = Counter()
    allowed = []
    quality_by_name = {}
    for index, values in enumerate(product(*choices), start=1):
        settings = dict(zip(AXES, values, strict=True))
        case = Case(**(defaults | settings | {"name": f"candidate-{index:04d}"}))
        if case.variant not in variants or any(type(getattr(case, field)) is not int or getattr(case, field) < 1
                                              for field in ("prompt", "output", "batch", "prefill_step")):
            raise ValueError(f"Invalid variant or workload dimensions in {case.name}")
        model = variants[case.variant].config
        context = model.get("text_config", model).get("max_position_embeddings")
        if any(getattr(case, field) < limits.get(f"min_{field}", 1) for field in ("prompt", "output", "batch")):
            rejected["below_workload_minimum"] += 1
        elif context and case.prompt + case.output > context:
            rejected["exceeds_model_context"] += 1
        elif case.single and case.batch != 1:
            rejected["single_request_path_requires_batch_one"] += 1
        elif case.kv_bits is not None and case.quantized_kv_start > case.prompt + case.output:
            rejected["kv_conversion_outside_workload"] += 1
        else:
            kv_format = "float" if case.kv_bits is None else str(case.kv_bits)
            quality = manifest["variants"][case.variant].get("quality", {}).get(kv_format)
            if quality is not None and not math.isfinite(quality):
                raise ValueError(f"{case.variant}: quality score must be finite")
            if "min_quality" in limits and (quality is None or quality < limits["min_quality"]):
                rejected["no_quality_evidence_at_required_level"] += 1
                continue
            allowed.append(case)
            quality_by_name[case.name] = quality
    if not allowed:
        raise ValueError(f"No compatible candidates after applying the constraints: {dict(rejected)}")
    return validate_cases(allowed, variants), variants, quality_by_name, dict(rejected)


def candidate_cost(case, variant, quality):
    try:
        storage = weight_and_kv(case, variant)
    except (KeyError, ValueError):
        return Candidate(case, variant.weights, None, "weights_only", None, None, quality)

    if case.kv_bits is None:
        prefill_cache = storage["prefill_live_full_attention_kv_bytes"]
        output_cache = storage["requested_end_live_full_attention_kv_bytes"]
        quantized_score = 0
        decode_score = 0
    else:
        prefill, decode = (storage["full_attention_cache"][phase] for phase in ("prefill", "decode"))
        prefill_cache = prefill["peak_cache_storage_bytes"]
        output_cache = decode["peak_cache_storage_bytes"]
        quantized_score = max((phase["largest_quantized_score"] or {}).get("bytes", 0) for phase in (prefill, decode))
        decode_score = (decode["largest_quantized_score"] or {}).get("bytes", 0)

    resident = variant.weights + max(prefill_cache, output_cache)
    model = variant.config.get("text_config", variant.config)
    tokens = case.batch * min(case.prefill_step, max(1, case.prompt - 1))
    width = max(model.get("hidden_size", 0), model.get("intermediate_size", 0))
    temporary = max(tokens * width * DTYPE_BYTES[variant.kv_dtype], quantized_score)
    memory = resident + temporary
    decode_memory = variant.weights + output_cache + decode_score
    evidence = "components_and_one_workspace"
    if not case.single and variant.kv_dtype == "bfloat16":
        try:
            replay = mlx_peak.estimate(variant.config, variant.weights, prompt=case.prompt, output=case.output,
                                       batch=case.batch, prefill_step=case.prefill_step,
                                       clear_after_prefill=case.clear_cache_after_prefill)
        except (KeyError, ValueError):
            pass
        else:
            memory = max(phase["managed_peak_bytes"] for scenario in replay["scenarios"].values()
                         for phase in scenario.values())
            decode_memory = max(scenario.get("decode", scenario["prefill"])["managed_peak_bytes"]
                                for scenario in replay["scenarios"].values())
            evidence = "dense_allocator_replay"

    full, tail = divmod(case.prompt - 1, case.prefill_step)
    # Streaming-work proxies. Every prefill forward reads weights and attends
    # over its prefix. Decode traffic per request amortizes the shared weights.
    chunks = full + bool(tail) + 1
    prefix_rows = case.prefill_step * full * (full + 1) // 2
    prefix_rows += (case.prompt - 1 if tail else 0) + case.prompt
    prefill_bytes = chunks * variant.weights + prefix_rows * prefill_cache // case.prompt
    decode_bytes = (variant.weights + output_cache + case.batch - 1) // case.batch
    return Candidate(case, resident, memory, evidence, prefill_bytes, decode_bytes, quality, decode_memory)


def dominates(left, right):
    comparisons = tuple(zip(left, right, strict=True))
    return all(a <= b for a, b in comparisons) and any(a < b for a, b in comparisons)


def frontier(items, costs):
    scored = [(item, costs(item)) for item in items]
    return [item for item, cost in scored if not any(dominates(other, cost) for _, other in scored)]


def comparable(item):
    # A caller-supplied shared quality scale permits cross-precision comparison.
    # Otherwise each weight and KV format retains its own performance frontier.
    return ("quality_scored",) if item.quality_score is not None else item.precision


def modeled_cost(item):
    case = item.case
    return (item.memory_priority_bytes or math.inf, item.prefill_traffic_bytes or math.inf,
            item.decode_traffic_per_request_bytes or math.inf, -case.prompt, -case.output,
            -case.batch, -(item.quality_score or 0), item.decode_memory_priority_bytes or math.inf)


def shortlist(items, budget, count, reserve_bytes, decode_budget=None):
    groups = {}
    for item in items:
        groups.setdefault(comparable(item), []).append(item)
    frontier_items = [item for group in groups.values() for item in frontier(group, modeled_cost)]
    unscored = [item for item in items if item.memory_priority_bytes is None]
    def projected_overage(item):
        peak = item.memory_priority_bytes or math.inf
        sustained = item.decode_memory_priority_bytes or math.inf
        return max(0, peak + reserve_bytes - budget,
                   sustained + reserve_bytes - decode_budget if decode_budget is not None else 0)

    within = [item for item in frontier_items if projected_overage(item) == 0]
    pool = within or [item for item in frontier_items if item.memory_priority_bytes is not None]
    selected = {}

    def take(values, key, reason):
        remaining = (item for item in values if item.case.name not in selected)
        candidate = min(remaining, key=key, default=None)
        if candidate is not None and len(selected) < count:
            selected[candidate.case.name] = reason

    def mem(item):
        return (projected_overage(item), modeled_cost(item)[0], item.decode_memory_priority_bytes or math.inf,
                -int(item.case.clear_cache_after_prefill), modeled_cost(item)[1], item.case.name)

    take(pool, mem, "lowest_modeled_peak")
    # Try a representative of each precision before spending several trials
    # on the same format. Workspace estimates vary in fidelity by precision.
    by_name = {item.case.name: item for item in items}
    while len(selected) < count:
        covered = {by_name[name].precision for name in selected}
        alternatives = [item for item in frontier_items if item.precision not in covered
                        and item.memory_priority_bytes is not None]
        if not alternatives:
            break
        take(alternatives, mem, "different_precision")
    take(pool, lambda item: (modeled_cost(item)[1], *mem(item)), "lowest_prefill_traffic")
    take(pool, lambda item: (modeled_cost(item)[2], *mem(item)), "lowest_decode_traffic_per_request")
    if any(item.quality_score is not None for item in pool):
        take([item for item in pool if item.quality_score is not None],
             lambda item: (-item.quality_score, *mem(item)), "highest_supplied_quality")
    # A projection alone never rules a case out.
    alternatives = sorted(frontier_items, key=mem)
    while len(selected) < min(count, len(items)):
        prior = len(selected)
        take(unscored, lambda item: (item.resident_bytes, item.case.name), "unmodeled_workspace")
        take(alternatives, mem, "other_modeled_tradeoff")
        if len(selected) == prior:
            take(items, mem, "verify_outside_modeled_frontier")
    return frontier_items, selected


def optimize(manifest, directory, budget, count, reserve_bytes=0, decode_budget=None):
    cases, variants, quality, rejected = enumerate_cases(manifest, directory)
    items = [candidate_cost(case, variants[case.variant], quality[case.name]) for case in cases]
    fronts, selected = shortlist(items, budget, count, reserve_bytes, decode_budget)
    return items, variants, {
        "runtime": "MLX-LM",
        "working_process_budget_bytes": budget,
        "decode_p95_budget_bytes": decode_budget,
        "process_reserve_bytes_for_prioritization": reserve_bytes,
        "rejected_constraints": rejected,
        "candidates": [asdict(item) for item in items],
        "modeled_frontier": [item.case.name for item in fronts],
        "shortlist": [{"name": name, "reason": reason} for name, reason in selected.items()],
    }


def verified_frontier(items, readings):
    groups = {}
    for item in items:
        trial = readings.get(item.case.name)
        if trial is not None and trial["status"] == "fits_measured_budget":
            groups.setdefault(comparable(item), []).append(item)

    def cost(item):
        trial = readings[item.case.name]
        case = item.case
        return (trial["process_peak_bytes"], trial["median_first_response_seconds"],
                -(trial["median_decode_tokens_per_second"] or 0), -case.prompt, -case.output,
                -case.batch, -(item.quality_score or 0))

    return [item.case.name for values in groups.values() for item in frontier(values, cost)]


def verify(items, variants, selected, budget, decode_budget, trials, timeout):
    wanted = set(selected)
    pool = {item.case.name: item.case for item in items}
    cases = [pool[name] for name in selected]
    for name in sorted({case.variant for case in cases}):
        check_checkpoint(name, variants[name])
    readings = {name: [] for name in wanted}
    for repeat in range(trials):
        shift = repeat % len(cases)
        for case in cases[shift:] + cases[:shift]:
            readings[case.name].append(measure_case(case, variants[case.variant].checkpoint, timeout))
    return {case.name: summarize_trials(case, readings[case.name], budget, decode_budget) for case in cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--budget-mib", type=int, required=True)
    parser.add_argument("--decode-p95-budget-mib", type=int)
    parser.add_argument("--process-reserve-mib", type=int, default=0,
                        help="Optional allowance for process costs outside MLX")
    parser.add_argument("--shortlist", type=int, default=4)
    parser.add_argument("--verify", action="store_true", help="Profile only the proposed shortlist on local checkpoints")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--freeze", type=Path, help="Write the plan before any local verification")
    args = parser.parse_args()
    if min(args.budget_mib, args.shortlist, args.trials, args.timeout_seconds) < 1 or args.process_reserve_mib < 0:
        parser.error("Budgets, shortlist size, trials and timeout must be positive; reserve must be nonnegative")
    if args.decode_p95_budget_mib is not None and args.decode_p95_budget_mib < 1:
        parser.error("Decode p95 budget must be positive")
    budget = args.budget_mib * MIB
    decode_budget = args.decode_p95_budget_mib * MIB if args.decode_p95_budget_mib is not None else None
    try:
        manifest = json.loads(args.manifest.read_bytes())
        items, variants, report = optimize(manifest, args.manifest.parent, budget, args.shortlist,
                                           args.process_reserve_mib * MIB, decode_budget)
        if args.freeze is not None:
            with args.freeze.open("x") as target:
                target.write(json.dumps(report, indent=2) + "\n")
        if args.verify:
            candidates = [entry["name"] for entry in report["shortlist"]]
            readings = verify(items, variants, candidates, budget, decode_budget, args.trials, args.timeout_seconds)
            report.update(measurements=readings, verified_frontier=verified_frontier(items, readings))
        print(json.dumps(report, indent=2))
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
