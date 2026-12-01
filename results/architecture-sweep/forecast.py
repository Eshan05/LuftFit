"""Generate guarded cold-prefill schedules and freeze unmeasured workloads."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

from collect import HOLDOUT, REFINE, TRAIN

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qwen3-plan"))
from capture.extract import load_events, prefill
from fit_plan import aligned, signature, transcript
from replay_plan import timeline_peak


BUDGETS_MIB = (48, 64, 80, 96, 112, 128, 160, 192)
REPEATS = 3


def write_json(path, value):
    with path.open("x") as target:
        json.dump(value, target, separators=(",", ":"), sort_keys=True)
        target.write("\n")


def hash_file(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def trace_row(prefix, *, coarse_window=False):
    result = json.loads(prefix.with_suffix(".json").read_bytes())
    full_trace = result.get("observer_mode", "full") == "full"
    (offset, queries, initial, events, dispatches, peak), = prefill(
        prefix, require_dispatch=full_trace,
        use_boundary=result.get("observer_mode") == "buffered-boundary" and not coarse_window,
    )
    if offset != 0:
        raise ValueError("Expected one cold prefill chunk")
    allocations, releases, external, residual = transcript(events, 0)
    if external:
        raise ValueError("Unexpected release of a pre-existing allocation")
    source_files = [prefix.with_suffix(ext) for ext in (".json", ".log")]
    _, allocator = load_events(prefix)
    source_files.append(allocator)
    if full_trace:
        source_files.append(allocator.with_suffix(".dispatch"))
    return {
        "queries": queries, "entry_bytes": initial, "exact_peak_bytes": peak,
        "requests": [allocation.requested for allocation in allocations],
        "releases": releases, "small_bytes": residual, "signatures": signature(allocations, dispatches),
        "sources": {source.suffix[1:]: hash_file(source) for source in source_files},
    }


def read_measurements(directory):
    measurements = {}
    for folder in sorted((directory / "fixtures").iterdir()):
        name = folder.name
        metadata = json.loads((folder / "metadata.json").read_bytes())
        traces = []
        for phase, prompts in (("train", TRAIN), ("refine", REFINE)):
            for prompt in prompts:
                run = directory / phase / name / f"{prompt}-1"
                try:
                    traces.append(trace_row(run))
                except (AssertionError, StopIteration, ValueError) as error:
                    traces.append({
                        "queries": prompt - 1,
                        "trace_error": f"{type(error).__name__}: {error}".replace(str(directory), "<scratch>"),
                        "result_sha256": hash_file(run.with_suffix(".json")),
                    })
        measurements[name] = {"metadata": metadata, "traces": sorted(traces, key=lambda row: row["queries"])}
    return measurements


def infer_size(queries, sizes, query):
    if len(set(sizes)) == 1:
        return sizes[0]
    for power in (1, 2):
        coefficients = {Fraction(size, length ** power) for length, size in zip(queries, sizes)}
        if len(coefficients) == 1:
            predicted = coefficients.pop() * query ** power
            if predicted.denominator == 1:
                return int(predicted)
    slope = Fraction(sizes[-1] - sizes[0], queries[-1] - queries[0])
    if all(size == sizes[0] + slope * (length - queries[0]) for length, size in zip(queries, sizes)):
        predicted = sizes[0] + slope * (query - queries[0])
        if predicted.denominator == 1:
            return int(predicted)
    raise ValueError("A large allocation has no consistent size rule")


def predict(trace_group, query, *, infer=infer_size, include_requests=False):
    if len(trace_group) < 3:
        raise ValueError("Fewer than three traces share this allocation sequence")
    queries = [row["queries"] for row in trace_group]
    requests = [infer(queries, amounts, query)
                for amounts in zip(*(row["requests"] for row in trace_group), strict=True)]
    sizes = list(map(aligned, requests))
    entry, = {row["entry_bytes"] for row in trace_group}
    schedules = {tuple(row["releases"]) for row in trace_group}
    lows = [timeline_peak(entry, sizes, schedule, (), 0) for schedule in schedules]
    prediction = {
        "lower_bytes": min(lows),
        "upper_bytes": max(lows) + max(row["small_bytes"] for row in trace_group),
        "allocation_signature": trace_group[0]["signatures"][0],
        "dispatch_and_kernel_signatures": sorted({tuple(row["signatures"][1:]) for row in trace_group},
                                                 key=repr),
        "train_queries": queries,
        "release_schedules": len(schedules),
    }
    if include_requests:
        prediction["requests"] = requests
    return prediction


def freeze(measurements, calibration_hash, prompts=HOLDOUT):
    workloads = []
    for name, model in sorted(measurements.items()):
        groups = defaultdict(list)
        traces = model["traces"]
        for trace in traces:
            if "trace_error" not in trace:
                groups[trace["signatures"][0]].append(trace)
        for prompt in prompts:
            query = prompt - 1
            before = max((row for row in traces if row["queries"] < query), key=lambda row: row["queries"])
            after = min((row for row in traces if row["queries"] > query), key=lambda row: row["queries"])
            row = {"model": name, "prompt": prompt}
            if any("trace_error" in bracket for bracket in (before, after)):
                row["unsupported"] = "A bracket trace could not be reconciled"
            else:
                fraction = Fraction(query - before["queries"], after["queries"] - before["queries"])
                row["interpolation_bytes"] = round(
                    before["exact_peak_bytes"] + fraction * (after["exact_peak_bytes"] - before["exact_peak_bytes"])
                )
                left = before["signatures"][0]
                right = after["signatures"][0]
                if left != right:
                    row["unsupported"] = "Adjacent calibration traces use different allocation sequences"
                elif len({trace["entry_bytes"] for trace in groups[left]}) != 1:
                    row["unsupported"] = "Entry allocation size varied"
                else:
                    try:
                        row["replay"] = predict(groups[left], query)
                    except ValueError as error:
                        row["unsupported"] = str(error)
            workloads.append(row)
    return {
        "calibration_sha256": calibration_hash, "budget_grid_mib": BUDGETS_MIB, "runs_per_prompt": REPEATS,
        "workloads": workloads,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--capture-dir", type=Path, help="Read and archive calibration traces before forecasting")
    args = parser.parse_args()
    if args.capture_dir:
        write_json(args.calibration, read_measurements(args.capture_dir))
    write_json(args.frozen, freeze(json.loads(args.calibration.read_bytes()), hash_file(args.calibration)))


if __name__ == "__main__":
    main()
