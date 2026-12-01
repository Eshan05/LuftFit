"""Score frozen forecasts against cold native measurement runs."""

import argparse
import json
from pathlib import Path
from statistics import median

from forecast import hash_file, trace_row, write_json


MIB = 1 << 20
UNITS = {"B": 1, "KiB": 1 << 10, "MiB": MIB, "GiB": 1 << 30}


def archive(frozen, directory, *, holdout_dir="holdout", diagnostic_dir="diagnostic"):
    results = []
    for spec in frozen["workloads"]:
        name, prompt = spec["model"], spec["prompt"]
        ordinary = []
        for repeat in range(1, frozen["runs_per_prompt"] + 1):
            path = directory / holdout_dir / name / f"{prompt}-{repeat}.json"
            result = json.loads(path.read_bytes())
            ordinary.append(result | {"result_sha256": hash_file(path), "log_sha256": hash_file(path.with_suffix(".log"))})
        diagnostic = directory / diagnostic_dir / name / f"{prompt}-1"
        probe = json.loads(diagnostic.with_suffix(".json").read_bytes())
        try:
            trace = trace_row(diagnostic)
        except (AssertionError, StopIteration, ValueError) as error:
            trace = {"trace_error": f"{type(error).__name__}: {error}".replace(str(directory), "<scratch>")}
        results.append({"model": name, "prompt": prompt, "ordinary": ordinary, "diagnostic": probe | trace})
    return results


def prefill_peak(row, prompt, tracing):
    if row["tokens"] != prompt or row["context"] != 4096 or row["tracing"] != tracing:
        raise ValueError("Measurement differs from the frozen workload")
    (forward,) = row["prefill"]
    if forward["processed"] != prompt - 1:
        raise ValueError("Expected one forward on the full cold prompt minus its last token")
    peak = forward["peak"]
    return round(peak["value"] * UNITS[peak["unit"]])


def error_stats(rows, key, budgets):
    errors = [row[key] / row["observed_max_bytes"] - 1 for row in rows]
    return {
        "cases": len(rows),
        "median_absolute_error_pct": 100 * median(map(abs, errors)) if errors else None,
        "max_absolute_error_pct": 100 * max(map(abs, errors)) if errors else None,
        "underestimates_over_1_pct": sum(error < -0.01 for error in errors),
        "false_fits": sum(row[key] <= budget * MIB < row["observed_max_bytes"]
                          for row in rows for budget in budgets),
        "false_exclusions": sum(row["observed_max_bytes"] <= budget * MIB < row[key]
                                for row in rows for budget in budgets),
        "budget_comparisons": len(rows) * len(budgets),
    }


def evaluate(frozen, observations):
    rows = []
    for spec, measured in zip(frozen["workloads"], observations, strict=True):
        name, prompt = spec["model"], spec["prompt"]
        if (name, prompt) != (measured["model"], measured["prompt"]):
            raise ValueError("Holdout cases do not match the frozen order")
        if len(measured["ordinary"]) != frozen["runs_per_prompt"]:
            raise ValueError("Holdout case is missing ordinary runs")
        peaks = [prefill_peak(run, prompt, tracing=False) for run in measured["ordinary"]]
        diagnostic = measured["diagnostic"]
        row = {
            "model": name, "prompt": prompt, "observed_min_bytes": min(peaks), "observed_max_bytes": max(peaks),
            "diagnostic_printed_bytes": prefill_peak(diagnostic, prompt, tracing=True),
        }
        if "interpolation_bytes" in spec:
            row["interpolation_bytes"] = spec["interpolation_bytes"]
        if "replay" in spec:
            plan = spec["replay"]
            row["replay_upper_bytes"] = plan["upper_bytes"]
            row["replay_lower_bytes"] = plan["lower_bytes"]
            signatures = diagnostic.get("signatures")
            row["diagnostic_allocation_match"] = bool(signatures and signatures[0] == plan["allocation_signature"])
            row["diagnostic_dispatch_and_kernel_match"] = bool(
                signatures and signatures[1:] in plan["dispatch_and_kernel_signatures"]
            )
        else:
            row["unsupported"] = spec["unsupported"]
        rows.append(row)
    budgets = frozen["budget_grid_mib"]
    replay = [row for row in rows if "replay_upper_bytes" in row]
    interpolation = [row for row in rows if "interpolation_bytes" in row]
    return {
        "architectures_measured": len({row["model"] for row in rows}),
        "architectures_with_forecasts": len({row["model"] for row in replay}),
        "cases_measured": len(rows),
        "ordinary_runs": len(rows) * frozen["runs_per_prompt"],
        "budget_grid_mib": budgets,
        "replay_upper": error_stats(replay, "replay_upper_bytes", budgets),
        "interpolation_on_replay_cases": error_stats(replay, "interpolation_bytes", budgets),
        "interpolation_all": error_stats(interpolation, "interpolation_bytes", budgets),
        "diagnostic_allocation_matches": sum(row["diagnostic_allocation_match"] for row in replay),
        "diagnostic_dispatch_and_kernel_matches": sum(row["diagnostic_dispatch_and_kernel_match"] for row in replay),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--capture-dir", type=Path)
    args = parser.parse_args()
    frozen = json.loads(args.frozen.read_bytes())
    if args.capture_dir:
        write_json(args.observations, archive(frozen, args.capture_dir))
    comparison = evaluate(frozen, json.loads(args.observations.read_bytes()))
    write_json(args.comparison, comparison)


if __name__ == "__main__":
    main()
