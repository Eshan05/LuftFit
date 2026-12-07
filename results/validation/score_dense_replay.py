"""Regenerate the dense replay scorecard from the archived paired trials."""

import json
from pathlib import Path
from statistics import median

INPUTS = Path(__file__).resolve().parent / "inputs/dense-replay"
METHODS = (
    ("Weights + KV", "weights_plus_kv", None),
    ("Metadata replay, per layer", "metadata_replay", "per_layer_release"),
    ("Metadata replay, per forward", "metadata_replay", "per_forward_release"),
    ("Probed replay, per layer", "probed_replay", "per_layer_release"),
    ("Probed replay, per forward", "probed_replay", "per_forward_release"),
)


def score(cases, budgets):
    scores = {}
    for phase in ("prefill", "decode"):
        scores[phase] = {}
        for label, kind, schedule in METHODS:
            points = []
            for case in cases:
                row = case["phases"][phase]
                predicted = (
                    row[kind] if schedule is None
                    else row["replays"][kind][schedule]["active_peak_bytes"]
                )
                points.append((predicted, row["observed_active_median"], row["observed_active_worst"]))

            scores[phase][label] = {
                "median_absolute_error_pct": 100 * median(
                    abs(predicted - observed) / observed for predicted, observed, _ in points
                ),
                "false_fits": sum(
                    predicted <= budget < worst for predicted, _, worst in points for budget in budgets
                ),
                "false_rejects": sum(
                    worst <= budget < predicted for predicted, _, worst in points for budget in budgets
                ),
                "case_budget_pairs": len(points) * len(budgets),
            }
    return scores


if __name__ == "__main__":
    cases = json.loads((INPUTS / "paired-comparison.json").read_text())["cases"]
    budgets = json.loads((INPUTS / "budget-grid.json").read_text())["budgets_bytes"]
    print(json.dumps(score(cases, budgets), indent=2))
