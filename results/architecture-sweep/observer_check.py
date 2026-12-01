"""Alternate paired cold runs with the existing MLX observer on and off."""

import argparse
import json
from pathlib import Path

from collect import CONTEXT, run
from forecast import hash_file, write_json


MODELS = ("llama", "glm4_moe_lite", "qwen3_5_moe")
PROMPT = 1537


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--observer", type=Path, required=True)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--compare-modes", action="store_true",
                          help="Compare the original and buffered allocator probes with ordinary runs")
    variants.add_argument("--paired-mode", choices=("buffered-caller", "buffered-boundary"),
                          help="Compare ordinary runs with a lightweight observer")
    args = parser.parse_args()
    modes = ("ordinary", "full", "allocator", "buffered", "buffered-sites") if args.compare_modes else (
        "ordinary", "observed")
    repeats = len(modes) if args.compare_modes else 3
    if args.paired_mode:
        modes = ("ordinary", args.paired_mode)
        repeats = 5
    results = []
    for name in MODELS:
        folder = args.output / name
        folder.mkdir(parents=True)
        for pair in range(1, repeats + 1):
            offset = (pair - 1) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                observer = None if mode == "ordinary" else args.observer
                prefix = folder / f"{pair}-{mode}"
                run(prefix, args.fixtures / name / "store", f"{name}:latest", PROMPT, CONTEXT, observer,
                    observer_mode="full" if mode in {"ordinary", "observed"} else mode)
                result = prefix.with_suffix(".json")
                results.append({"model": name, "pair": pair, "mode": mode, "run": json.loads(result.read_bytes()),
                                "result_sha256": hash_file(result), "log_sha256": hash_file(prefix.with_suffix(".log"))})
    write_json(args.output / "observer-check.json", results)


if __name__ == "__main__":
    main()
