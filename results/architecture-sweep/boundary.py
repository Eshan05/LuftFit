"""Validate cache-aware replay for cold single-chunk native Ollama 0.40.19."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from collect import BOUNDARY_HOLDOUT, BOUNDARY_TRAIN, MARKER_HOLDOUT
from evaluate import archive, error_stats, evaluate
from forecast import freeze, hash_file, infer_size, predict, trace_row, write_json


# The ten checkpoints have at least one layer using this full-attention cache.
# Its initial append rounds allocated token slots up to the next growth block.
# Source: Ollama v0.40.19, mlxrunner/cache/kvcache.go, NewKVCache and appendKV.
BLOCK_TOKENS = 256


def allocated_slots(queries):
    return (queries + BLOCK_TOKENS - 1) // BLOCK_TOKENS * BLOCK_TOKENS


def padding_slots(queries):
    return allocated_slots(queries) - queries


def infer_with_capacity(queries, sizes, target):
    try:
        return infer_size(queries, sizes, target)
    except ValueError:
        pass
    for power in (1, 2):
        predictions = {Fraction(size * allocated_slots(target) ** power, allocated_slots(query) ** power)
                       for query, size in zip(queries, sizes, strict=True)}
        if len(predictions) == 1:
            predicted = predictions.pop()
            if predicted.denominator == 1:
                return int(predicted)
    ratios = {Fraction(size, query * allocated_slots(query))
              for query, size in zip(queries, sizes, strict=True)}
    if len(ratios) == 1:
        predicted = ratios.pop() * target * allocated_slots(target)
        if predicted.denominator == 1:
            return int(predicted)
    raise ValueError("A large allocation has no consistent size rule")


def read_calibration(directory):
    models = {}
    for folder in sorted((directory / "fixtures").iterdir()):
        metadata = json.loads((folder / "metadata.json").read_bytes())
        traces = []
        for prompt in BOUNDARY_TRAIN:
            prefix = directory / "boundary-train" / folder.name / f"{prompt}-1"
            try:
                trace = trace_row(prefix)
            except (AssertionError, StopIteration, ValueError) as error:
                trace = {
                    "queries": prompt - 1,
                    "trace_error": f"{type(error).__name__}: {error}".replace(str(directory), "<scratch>"),
                    "result_sha256": hash_file(prefix.with_suffix(".json")),
                }
            traces.append(trace)
        models[folder.name] = {"metadata": metadata, "traces": traces}
    return models


def cache_regime(traces, query):
    return [trace for trace in traces if padding_slots(trace["queries"]) == padding_slots(query)]


def bracket(regime, query):
    before = [trace for trace in regime if trace["queries"] < query]
    after = [trace for trace in regime if trace["queries"] > query]
    if not before or not after:
        raise ValueError("No bracketing traces with the same cache padding")
    left, right = before[-1], after[0]
    if any("trace_error" in trace for trace in (left, right)):
        raise ValueError("A cache-matched bracket trace could not be reconciled")
    return left, right


def cache_aware_replay(regime, left, right, query):
    if left["signatures"][0] != right["signatures"][0]:
        raise ValueError("Cache-matched bracket traces use different allocation sites")
    same_sites = [trace for trace in regime if trace.get("signatures", (None,))[0] == left["signatures"][0]]
    if len({trace["entry_bytes"] for trace in same_sites}) != 1:
        raise ValueError("Entry allocation size varied")
    replay = predict(same_sites, query, infer=infer_with_capacity, include_requests=True)
    return replay | {"capacity_slots": allocated_slots(query), "padding_slots": padding_slots(query)}


def freeze_boundary(calibration, hash_value, prompts=BOUNDARY_HOLDOUT):
    adjacent = freeze(calibration, hash_value, prompts=prompts)
    workloads = []
    for original in adjacent["workloads"]:
        traces = calibration[original["model"]]["traces"]
        row = {key: value for key, value in original.items() if key not in {"replay", "unsupported"}}
        query = original["prompt"] - 1
        regime = cache_regime(traces, query)
        try:
            left, right = bracket(regime, query)
            fraction = Fraction(query - left["queries"], right["queries"] - left["queries"])
            row["same_cache_interpolation_bytes"] = round(
                left["exact_peak_bytes"] + fraction * (right["exact_peak_bytes"] - left["exact_peak_bytes"])
            )
            row["replay"] = cache_aware_replay(regime, left, right, query)
        except ValueError as error:
            row["unsupported"] = str(error)
        workloads.append(row)
    return {"adjacent": adjacent, "cache_aware": adjacent | {"workloads": workloads}}


def evaluate_boundary(frozen, observations):
    results = {}
    for key, trial in frozen.items():
        result = evaluate(trial, observations)
        for row, spec, observed in zip(result["rows"], trial["workloads"], observations, strict=True):
            # The direct-caller observer does not collect dispatch signatures.
            row.pop("diagnostic_dispatch_and_kernel_match", None)
            if "same_cache_interpolation_bytes" in spec:
                row["same_cache_interpolation_bytes"] = spec["same_cache_interpolation_bytes"]
            if "replay" in spec and "requests" in spec["replay"]:
                row["diagnostic_request_match"] = spec["replay"]["requests"] == observed["diagnostic"].get("requests")
        result.pop("diagnostic_dispatch_and_kernel_matches", None)
        results[key] = result
    shared = {(row["model"], row["prompt"])
              for row in results["adjacent"]["rows"] if "replay_upper_bytes" in row}
    candidates = [row for row in results["cache_aware"]["rows"]
                  if "replay_upper_bytes" in row and (row["model"], row["prompt"]) in shared]
    old = [row for row in results["adjacent"]["rows"]
           if any((c["model"], c["prompt"]) == (row["model"], row["prompt"]) for c in candidates)]
    budget = results["cache_aware"]["budget_grid_mib"]
    rows = results["cache_aware"]["rows"]
    cache_interpolation = [row for row in rows if "same_cache_interpolation_bytes" in row]
    results["same_cache_interpolation_all"] = error_stats(cache_interpolation, "same_cache_interpolation_bytes", budget)
    results["same_cache_interpolation_on_replay_cases"] = error_stats(
        [row for row in cache_interpolation if "replay_upper_bytes" in row], "same_cache_interpolation_bytes", budget
    )
    results["paired"] = {key: error_stats(rows, "replay_upper_bytes", budget) if rows else None
                         for key, rows in (("adjacent", old), ("cache_aware", candidates))}
    return results


def compare_windows(directory, calibration):
    rows = []
    for model, fixture in sorted(calibration.items()):
        for exact in fixture["traces"]:
            query = exact["queries"]
            prefix = directory / "boundary-train" / model / f"{query + 1}-1"
            row = {"model": model, "queries": query}
            if "trace_error" in exact:
                row["exact_error"] = exact["trace_error"]
            else:
                try:
                    coarse = trace_row(prefix, coarse_window=True)
                except (AssertionError, StopIteration, ValueError) as error:
                    row["coarse_error"] = f"{type(error).__name__}: {error}".replace(str(directory), "<scratch>")
                else:
                    row.update(exact_allocations=len(exact["requests"]), coarse_allocations=len(coarse["requests"]),
                               same_sequence=exact["signatures"][0] == coarse["signatures"][0])
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    compiler = subparsers.add_parser("freeze")
    compiler.add_argument("calibration", type=Path)
    compiler.add_argument("frozen", type=Path)
    compiler.add_argument("--capture-dir", type=Path)
    compiler.add_argument("--marker-round", action="store_true")
    scorer = subparsers.add_parser("score")
    scorer.add_argument("frozen", type=Path)
    scorer.add_argument("observations", type=Path)
    scorer.add_argument("comparison", type=Path)
    scorer.add_argument("--capture-dir", type=Path)
    windows = subparsers.add_parser("check-windows")
    windows.add_argument("capture_dir", type=Path)
    windows.add_argument("calibration", type=Path)
    windows.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        if args.capture_dir:
            write_json(args.calibration, read_calibration(args.capture_dir))
        measurements = json.loads(args.calibration.read_bytes())
        prompts = MARKER_HOLDOUT if args.marker_round else BOUNDARY_HOLDOUT
        write_json(args.frozen, freeze_boundary(measurements, hash_file(args.calibration), prompts))
    elif args.action == "score":
        frozen = json.loads(args.frozen.read_bytes())
        if args.capture_dir:
            write_json(args.observations, archive(frozen["cache_aware"], args.capture_dir,
                                                  holdout_dir="boundary-holdout",
                                                  diagnostic_dir="boundary-diagnostic"))
        observations = json.loads(args.observations.read_bytes())
        write_json(args.comparison, evaluate_boundary(frozen, observations))
    else:
        calibration = json.loads(args.calibration.read_bytes())
        write_json(args.output, compare_windows(args.capture_dir, calibration))


if __name__ == "__main__":
    main()
