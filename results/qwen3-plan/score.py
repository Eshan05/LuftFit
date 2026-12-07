"""Verify the allocator ledger and score frozen forecasts against ordinary runs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from fit_plan import compile_plan
from replay_plan import estimate


HERE = Path(__file__).resolve().parent
MIB = 1 << 20
UNITS = {"B": 1, "KiB": 1 << 10, "MiB": MIB, "GiB": 1 << 30}


def verify_ledger(archive):
    live = {}
    active = peak = native_peak = 0
    for time, operation, buffer, size, _, counter, high_water in archive["trace_rows"]:
        if operation in (1, 3):
            if buffer in live:
                raise ValueError("The trace allocates an already live buffer")
            live[buffer] = size
            active += size
        elif operation in (2, 4):
            if live.pop(buffer) != size:
                raise ValueError("Released size differs from allocated size")
            active -= size
        if active != counter:
            raise ValueError(f"Allocator counter differs at {time} ns")
        if archive["cache_miss_ns"] <= time <= archive["prefill_end_ns"]:
            peak = max(peak, active)
            native_peak = max(native_peak, high_water)
    if peak != native_peak:
        raise ValueError("Reconstructed prefill peak differs from the native high-water mark")
    return {"events": len(archive["trace_rows"]) - 1, "prefill_peak_bytes": peak}


def read_peaks(runs, prompt, trials):
    if len(runs) != trials:
        raise ValueError(f"Expected {trials} runs at prompt {prompt}")
    for run in runs:
        if run["tokens"] != prompt or run["tracing"]:
            raise ValueError("Only cold, untraced holdout runs contribute to the score")
        peak = run["prefill"][-1]["peak"]
        yield peak["value"] * UNITS[peak["unit"]]


def check_signatures(observed, chunks, plan):
    if len(observed) != len(chunks):
        raise ValueError("Diagnostic trace is missing predicted chunks")
    different = []
    for actual, predicted in zip(observed, chunks):
        if (actual["offset"], actual["queries"]) != (predicted["offset"], predicted["queries"]):
            raise ValueError("Diagnostic trace chunk differs from the frozen workload")
        mode = plan["chunk_modes"][predicted["mode"]]
        allocation, dispatch, kernel = actual["signatures"]
        if (allocation != mode["allocation_sites_sha256"] or dispatch not in mode["dispatch_sites_sha256"]
                or kernel not in mode["kernel_sequences_sha256"]):
            different.append({"offset": actual["offset"], "queries": actual["queries"]})
    return different


def score(rows, key, budgets):
    ratios = [100 * (row[key] / row["observed_max_bytes"] - 1) for row in rows]
    predictions = [(row[key], row["observed_max_bytes"], budget * MIB)
                   for row in rows for budget in budgets]
    return {
        "median_absolute_error_pct": median(abs(error) for error in ratios),
        "maximum_absolute_error_mib": max(abs(row[key] - row["observed_max_bytes"]) for row in rows) / MIB,
        "underestimates_over_1_pct": sum(error < -1 for error in ratios),
        "false_fits": sum(predicted <= budget < observed for predicted, observed, budget in predictions),
        "false_exclusions": sum(observed <= budget < predicted for predicted, observed, budget in predictions),
        "budget_comparisons": len(predictions),
    }


def compare(forecast, observations, plan):
    rows = []
    if [row["prompt"] for row in forecast["rows"]] != [run["prompt"] for run in observations]:
        raise ValueError("Observed workloads differ from the frozen forecast")
    for expected, measured in zip(forecast["rows"], observations):
        prompt = expected["prompt"]
        peaks = list(read_peaks(measured["ordinary_runs"], prompt, forecast["runs_per_prompt"]))
        row = {
            "prompt": prompt, "observed_min_bytes": min(peaks), "observed_max_bytes": max(peaks),
            "manual_peak_bytes": expected["manual_peak_bytes"], "storage_floor_bytes": expected["storage_floor_bytes"],
        }
        try:
            regenerated = estimate(plan, forecast["holdout"], prompt)
        except ValueError as error:
            if expected["generated"] is not None:
                raise ValueError(f"Frozen forecast became unsupported: {prompt}") from error
            row["unsupported"] = expected["unsupported"]
        else:
            if regenerated != expected["generated"]:
                raise ValueError(f"Regenerated forecast differs at prompt {prompt}")
            row["generated_peak_bytes"] = regenerated["peak_bytes"]
            row["unexpected_chunks"] = check_signatures(measured["diagnostic_chunks"], regenerated["chunks"], plan)
        rows.append(row)
    paired = [row for row in rows if "generated_peak_bytes" in row]
    return {
        "total_workloads": len(rows), "paired_workloads": len(paired),
        "unexpected_workloads": sum(bool(row["unexpected_chunks"]) for row in paired),
        "scores": {key: score(paired, key, forecast["budget_grid_mib"]) for key in (
            "generated_peak_bytes", "manual_peak_bytes", "storage_floor_bytes")},
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    suffix = "-followup" if args.round == 2 else ""
    calibration = json.loads((HERE / f"calibration{suffix}.json").read_bytes())
    plan = compile_plan(calibration, split_short=args.round == 2)
    plan_bytes = (json.dumps(plan, indent=2) + "\n").encode()
    forecast_name = "followup-forecast.json" if suffix else "holdout-forecast.json"
    forecast = json.loads((HERE / forecast_name).read_bytes())
    if sha256(plan_bytes).hexdigest() != forecast["plan_sha256"]:
        parser.error("Plan differs from the plan used to freeze the forecast")
    observations = json.loads((HERE / f"observations{suffix}.json").read_bytes())
    result = compare(forecast, observations, plan)
    result["allocator_check"] = verify_ledger(json.loads((HERE / "allocator-ledger.json").read_bytes()))
    if args.output:
        with args.output.open("x") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
