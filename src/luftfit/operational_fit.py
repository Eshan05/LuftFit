"""Check saved MLX-LM trials against memory and responsiveness limits."""

import argparse
import json
from math import isfinite
from operator import gt, lt
from pathlib import Path

from .mlx_configurations import MIB


def positive_number(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def assess_case(trials, limits):
    workloads = set()
    readings = []
    violations = set()
    missing = set() if trials else {"completion"}
    for trial in trials:
        prompt = trial.get("prompt_tokens_per_request")
        output = trial.get("requested_output_tokens_per_request")
        batch = trial.get("batch")
        dimensions = (prompt, output, batch)
        known_workload = all(type(value) is int and value > 0 for value in dimensions)
        if known_workload:
            workloads.add(dimensions)

        status = trial.get("status")
        generated = trial.get("generated_tokens")
        if status == "failed":
            violations.add("completion")
            continue
        if status != "completed" or not known_workload or type(generated) is not int:
            missing.add("completion")
            continue
        if generated != batch * output:
            violations.add("completion")
            continue
        if trial.get("kv_bits") is not None and not trial.get("quantized_kv_layers"):
            missing.add("requested_kv_precision")

        phases = trial.get("phases", {})
        readings.append({
            "peak_process_bytes": trial.get("process_lifetime_high_water_bytes_at_benchmark_end"),
            "first_response_seconds": phases.get("prefill", {}).get("seconds"),
            "decode_tokens_per_second": phases.get("decode", {}).get("generated_tokens_per_second"),
        })

    if len(workloads) > 1:
        raise ValueError("trials for one case have different prompt lengths, output lengths, or batch sizes")
    observed = {}
    for metric, extreme, violates in (
        ("peak_process_bytes", max, gt),
        ("first_response_seconds", max, gt),
        ("decode_tokens_per_second", min, lt),
    ):
        values = [row[metric] for row in readings if positive_number(row[metric])]
        observed[metric] = extreme(values, default=None)
        if not values or len(values) < len(readings):
            missing.add(metric)
        if values and violates(observed[metric], limits[metric]):
            violations.add(metric)

    workload = None
    if workloads:
        prompt, output, batch = workloads.pop()
        workload = {"prompt_tokens": prompt, "output_tokens": output, "batch": batch,
                    "context_tokens": prompt + output}
    return {
        "status": "fail" if violations else "unverified" if missing else "pass",
        "workload": workload,
        "trials": len(trials),
        "completed_trials": len(readings),
        "worst_observed": observed,
        "violations": sorted(violations),
        "missing_evidence": sorted(missing),
    }


def evaluate(report, peak_process_bytes, max_first_response_seconds, min_decode_tokens_per_second):
    limits = {
        "peak_process_bytes": peak_process_bytes,
        "first_response_seconds": max_first_response_seconds,
        "decode_tokens_per_second": min_decode_tokens_per_second,
    }
    if not all(map(positive_number, limits.values())):
        raise ValueError("All three limits must be finite and positive")
    if "measurements" not in report:
        raise ValueError("Expected a saved MLX-LM configuration or optimizer measurement report")
    measured, complement = report["measurements"], report.get("complement", {})
    if measured.keys() & complement.keys():
        raise ValueError("Shortlist and complement measurements overlap")

    cases = {}
    longest = {}
    for name, row in (measured | complement).items():
        case = assess_case(row["trials"], limits)
        cases[name] = case
        if case["status"] == "pass":
            workload = case["workload"]
            group = workload["batch"], workload["output_tokens"]
            best = longest.get(group)
            if best is None or workload["context_tokens"] > best["context_tokens"]:
                longest[group] = workload | {"cases": [name]}
            elif workload["context_tokens"] == best["context_tokens"]:
                best["cases"].append(name)
    return {"limits": limits, "longest_passing_contexts": [longest[group] for group in sorted(longest)],
            "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--budget-mib", type=int, required=True, help="Maximum peak process footprint")
    parser.add_argument("--max-first-response-seconds", type=float, required=True)
    parser.add_argument("--min-decode-tokens-per-second", type=float, required=True)
    args = parser.parse_args()
    try:
        report = json.loads(args.measurements.read_bytes())
        result = evaluate(report, args.budget_mib * MIB,
                          args.max_first_response_seconds, args.min_decode_tokens_per_second)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
