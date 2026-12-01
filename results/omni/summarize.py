"""Score frozen prefill estimates against fresh Ollama runtime measurements."""
import argparse
from datetime import datetime
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
GIB = 2**30


def loading(phase_start, phase_end, samples):
    points = []
    warning = critical = 0.0
    for left, right in pairwise(samples):
        seconds = min(right["epoch"], phase_end) - max(left["epoch"], phase_start)
        if seconds <= 0:
            continue
        footprint = sum(p["footprint_bytes"] for p in left["processes"].values())
        if left["pressure"] == 2:
            warning += seconds
        if left["pressure"] == 4:
            critical += seconds
        points.append((footprint, seconds, right["epoch"] - left["epoch"]))
    elapsed = sum(span for _, span, _ in points)
    assert elapsed > 0
    remaining = elapsed * 0.95
    for footprint, span, _ in sorted(points):
        remaining -= span
        if remaining <= 0:
            break
    return {
        "process_tree_p95_bytes": footprint,
        "process_tree_sampled_peak_bytes": max(usage for usage, _, _ in points),
        "covered_seconds": elapsed,
        "intervals": len(points),
        "max_sample_gap_seconds": max(gap for _, _, gap in points),
        "host_warning_seconds": warning,
        "host_critical_seconds": critical,
    }


def timestamp(line):
    return datetime.fromisoformat(line.split()[0].removeprefix("time=")).timestamp()


def mlx_bytes(line, label):
    value, units = re.search(rf'memory\.{label}="([\d.]+) ([GMK]?i?B)"', line).groups()
    return float(value) * {"B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": GIB}[units]


def read_run(path):
    run = json.loads(path.read_text())
    case = run["case"]
    result = run["result"]
    log = path.with_suffix(".log").read_text().splitlines()
    start, = [line for line in log if 'msg="cache miss"' in line]
    forwards = [line for line in log if 'msg="mlx prompt forward"' in line]
    end, = [line for line in log if 'msg="MLX batch request finished"' in line]
    assert result["prompt_eval_count"] == case["input_tokens"]
    assert result["eval_count"] == case["max_output_tokens"]
    assert result["done_reason"] == "length"
    assert f'processed={case["input_tokens"] - 1} total={case["input_tokens"]} ' in forwards[-1]
    assert re.search(rf'\btotal={case["input_tokens"]} matched=0 cached=0\b', start)
    assert any('"MLX version"=0.32.5' in line for line in log)
    phases = (run["runner_samples"][0]["epoch"], timestamp(start), timestamp(forwards[-1]), timestamp(end))
    assert phases == tuple(sorted(phases))
    samples = run["runner_samples"]
    lifetime_high = max([p["lifetime_high_water_bytes"]
                         for s in samples for p in s["processes"].values() if p["label"] != "server"])
    return {
        "context": case["context"], "prompt": result["prompt_eval_count"], "output": result["eval_count"],
        "run": path.name, "weights_plus_kv_bytes": case["weights_plus_cache_bytes"],
        "predicted_replay_bytes": case["replay"]["scheduler_queue_peak_bytes"]["bytes"],
        "measured_active_after_prefill_bytes": mlx_bytes(forwards[-1], "active"),
        "measured_active_prefill_peak_bytes": mlx_bytes(forwards[-1], "peak"),
        "measured_active_request_peak_bytes": mlx_bytes(end, "peak"),
        "runner_lifetime_high_water_bytes": lifetime_high,
        "startup": loading(phases[0], phases[1], samples),
        "prefill": loading(phases[1], phases[2], samples),
        "decode": loading(phases[2], phases[3], samples),
        "paging_delta_pages": run["paging_delta_pages"],
        "prefill_seconds": result["prompt_eval_duration"] / 1e9,
        "decode_tokens_per_second": result["eval_count"] * 1e9 / result["eval_duration"],
        "max_prefill_chunk": max(int(re.search(r' tokens=(\d+) ', line)[1]) for line in forwards),
    }


def report(plan, rows, forecast_sha256):
    budgets = plan["hypothetical_active_budgets_gib"]
    scored = {}
    for method in ("weights_plus_kv_bytes", "predicted_replay_bytes"):
        pct_errors = [(row[method] / row["measured_active_prefill_peak_bytes"] - 1) * 100 for row in rows]
        judgments = {"correct_fit": 0, "correct_exclusion": 0, "false_fit": 0, "false_exclusion": 0, "rounding": 0}
        for row in rows:
            actual = row["measured_active_prefill_peak_bytes"] / GIB
            estimate = row[method] / GIB
            for budget in budgets:
                if abs(actual - budget) <= .005:
                    judgments["rounding"] += 1
                elif actual <= budget:
                    judgments["correct_fit" if estimate <= budget else "false_exclusion"] += 1
                else:
                    judgments["false_fit" if estimate <= budget else "correct_exclusion"] += 1
        scored[method] = {"signed_pct_errors": pct_errors,
                          "median_absolute_pct_error": median(map(abs, pct_errors)),
                          "decisions": judgments}
    return {"frozen_sha256": forecast_sha256,
            "budgets_gib": budgets, "rows": rows, "scores": scored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, default=HERE / "forecast.json")
    parser.add_argument("--runs", type=Path, default=HERE / "evidence")
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = args.forecast.read_bytes()
    plan = json.loads(frozen)
    runs = tuple(args.runs.glob(f"*-run{args.trial}.json"))
    if not runs:
        parser.error(f"No trial {args.trial} runs in {args.runs}")
    rows = sorted(map(read_run, runs), key=lambda row: row["context"])
    for row in rows:
        assert any(c["context"] == row["context"] and c["weights_plus_cache_bytes"] == row["weights_plus_kv_bytes"]
                   and c["replay"]["scheduler_queue_peak_bytes"]["bytes"] == row["predicted_replay_bytes"]
                   for c in plan["cases"])
    summary = report(plan, rows, sha256(frozen).hexdigest())
    with args.output.open("x") as output:
        json.dump(summary, output, indent=2)
        output.write("\n")
    for row in rows:
        print(row["context"], *(round(row[k] / GIB, 3) for k in
              ("weights_plus_kv_bytes", "predicted_replay_bytes", "measured_active_prefill_peak_bytes",
               "measured_active_request_peak_bytes", "runner_lifetime_high_water_bytes")),
              *(round(row[p]["process_tree_p95_bytes"] / GIB, 3) for p in ("startup", "prefill", "decode")),
              round(row["prefill_seconds"], 1), round(row["decode_tokens_per_second"], 1),
              row["paging_delta_pages"])
    print(json.dumps(summary["scores"], indent=2))


if __name__ == "__main__":
    main()
