"""Measure a frozen shortlist's complement for a held-out search audit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from luftfit.mlx_configurations import Case, load_variants
from luftfit.mlx_optimize import Candidate, comparable, verified_frontier, verify


def candidates(plan):
    return [Candidate(**(row | {"case": Case(**row["case"])})) for row in plan["candidates"]]


def audit(plan, readings):
    items = candidates(plan)
    candidate_names = {item.case.name for item in items}
    if set(readings) != candidate_names:
        raise ValueError("The audit needs one result per candidate in the frozen space")
    selected = {row["name"] for row in plan["shortlist"]}
    selected_readings = {name: readings[name] for name in selected}
    fits = {name for name, row in readings.items() if row["status"] == "fits_measured_budget"}
    complete_frontier = set(verified_frontier(items, readings))
    shortlist_frontier = set(verified_frontier(items, selected_readings))
    fastest = {}
    for item in items:
        key = comparable(item)
        if item.case.name in fits:
            fastest.setdefault(key, []).append(item.case.name)
    per_precision = []
    for precision, names in fastest.items():
        latency = lambda name: readings[name]["median_first_response_seconds"]
        full = min(names, key=latency)
        sampled = min((name for name in names if name in selected), key=latency, default=None)
        per_precision.append({
            "precision": precision,
            "feasible_candidates": len(names),
            "fastest_exhaustive": full,
            "fastest_shortlist": sampled,
            "exhaustive_first_response_seconds": latency(full),
            "shortlist_first_response_seconds": latency(sampled) if sampled else None,
        })
    return {
        "search_candidates": len(items), "shortlisted_candidates": len(selected),
        "observed_fits_in_search": len(fits), "observed_fits_in_shortlist": len(fits & selected),
        "unverified_candidates": sum(row["status"] == "unverified" for row in readings.values()),
        "exhaustive_frontier_size": len(complete_frontier),
        "exhaustive_frontier_found": len(complete_frontier & selected),
        "shortlist_verified_frontier": sorted(shortlist_frontier),
        "fastest_per_precision": per_precision,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_plan", type=Path)
    parser.add_argument("shortlist", type=Path, help="Shortlist capture or archived measurements for both phases")
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="Run every remaining candidate using local checkpoints")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    source.add_argument("--saved-complement", type=Path, help="Read complement measurements from a separate capture")
    args = parser.parse_args()
    if min(args.trials, args.timeout_seconds) < 1:
        parser.error("Trials and timeout must be positive")
    frozen = args.frozen_plan.read_bytes()
    plan_digest = sha256(frozen).hexdigest()
    plan = json.loads(frozen)
    observed = json.loads(args.shortlist.read_bytes())
    if "frozen_plan_sha256" in observed:
        matches_plan = observed["frozen_plan_sha256"] == plan_digest
    else:
        matches_plan = plan == {
            key: value for key, value in observed.items() if key not in {"measurements", "verified_frontier"}
        }
    if not matches_plan:
        raise ValueError("Shortlist measurements do not reference the frozen plan")
    readings = observed["measurements"]
    if set(readings) != {row["name"] for row in plan["shortlist"]}:
        raise ValueError("The first run must profile only the frozen shortlist")
    if args.manifest:
        items = candidates(plan)
        remaining = [item.case.name for item in items if item.case.name not in readings]
        variants = load_variants(json.loads(args.manifest.read_bytes()), args.manifest.parent)
        complement = verify(items, variants, remaining, plan["working_process_budget_bytes"],
                            plan["decode_p95_budget_bytes"], args.trials, args.timeout_seconds) if remaining else {}
    elif args.saved_complement:
        saved = json.loads(args.saved_complement.read_bytes())
        if "frozen_plan_sha256" in saved and saved["frozen_plan_sha256"] != plan_digest:
            raise ValueError("Saved complement references a different frozen plan")
        complement = saved.get("complement", saved)
    elif "complement" in observed:
        complement = observed["complement"]
    else:
        parser.error("Pass an archive containing the complement, --saved-complement, or --manifest")
    if readings.keys() & complement.keys():
        raise ValueError("Shortlist and complement measurements overlap")
    results = {"frozen_plan_sha256": plan_digest, "comparison": audit(plan, readings | complement),
               "complement": complement}
    with args.output.open("x") as target:
        target.write(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
