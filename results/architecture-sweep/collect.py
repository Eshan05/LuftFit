"""Collect native Ollama prefill measurements serially with a fresh server per run."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qwen3-plan" / "capture"))
from run_native import OBSERVER_MODES, run


TRAIN = (257, 513, 769, 1281, 1793, 2049)
REFINE = (641, 897, 1153, 1409, 1665, 1921)
HOLDOUT = (1025, 1537)
PILOT = (513,)
CONTEXT = 4096
BOUNDARY_TRAIN = tuple(query + 1 for query in (
    256, 511, 512, 513, 640, 767, 768, 769, 896, 1152,
    1279, 1280, 1281, 1408, 1664, 1791, 1792, 1793, 1920, 2048,
))
BOUNDARY_HOLDOUT = (1025, 1026, 1536, 1537)
MARKER_HOLDOUT = (1024, 1025, 1537, 1538)
PROMPTS = {
    "pilot": PILOT, "train": TRAIN, "refine": REFINE, "holdout": HOLDOUT, "diagnostic": HOLDOUT,
    "boundary-train": BOUNDARY_TRAIN, "boundary-holdout": BOUNDARY_HOLDOUT,
    "boundary-diagnostic": BOUNDARY_HOLDOUT,
    "marker-holdout": MARKER_HOLDOUT, "marker-diagnostic": MARKER_HOLDOUT,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=PROMPTS)
    parser.add_argument("--observer", type=Path)
    parser.add_argument("--observer-mode", choices=OBSERVER_MODES, default="full")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    if (args.observer is None) != args.phase.endswith("holdout"):
        parser.error("Collect holdouts uninstrumented and the other phases with the observer")
    if args.phase.endswith(("holdout", "diagnostic")) and not (args.output.parent / "frozen.json").is_file():
        parser.error("Freeze forecasts before measuring holdouts")
    model_dirs = (args.fixtures / model for model in args.models) if args.models else sorted(args.fixtures.iterdir())
    errors = []
    for folder in model_dirs:
        name = folder.name
        out = args.output / name
        out.mkdir(parents=True, exist_ok=True)
        for prompt in PROMPTS[args.phase]:
            for repeat in range(1, args.repeats + 1):
                prefix = out / f"{prompt}-{repeat}"
                try:
                    run(prefix, folder / "store", f"{name}:latest", prompt, CONTEXT, args.observer,
                        observer_mode=args.observer_mode)
                except Exception as error:
                    reason = {"model": name, "prompt": prompt, "repeat": repeat, "error": repr(error)}
                    errors.append(reason)
                    prefix.with_suffix(".error.json").write_text(json.dumps(reason, indent=2) + "\n")
                    print(reason, flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
