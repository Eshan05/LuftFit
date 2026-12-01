"""Collect native Ollama prefill measurements serially with a fresh server per run."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qwen3-plan" / "capture"))
from run_native import run


TRAIN = (257, 513, 769, 1281, 1793, 2049)
REFINE = (641, 897, 1153, 1409, 1665, 1921)
HOLDOUT = (1025, 1537)
PILOT = (513,)
CONTEXT = 4096


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=["pilot", "train", "refine", "holdout", "diagnostic"])
    parser.add_argument("--observer", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    prompts = {"pilot": PILOT, "train": TRAIN, "refine": REFINE, "holdout": HOLDOUT,
               "diagnostic": HOLDOUT}
    if (args.observer is None) != (args.phase == "holdout"):
        parser.error("Collect holdouts uninstrumented and the other phases with the observer")
    if args.phase in {"holdout", "diagnostic"} and not (args.output.parent / "frozen.json").is_file():
        parser.error("Freeze forecasts before measuring holdouts")
    model_dirs = (args.fixtures / model for model in args.models) if args.models else sorted(args.fixtures.iterdir())
    errors = []
    for folder in model_dirs:
        name = folder.name
        out = args.output / name
        out.mkdir(parents=True, exist_ok=True)
        for prompt in prompts[args.phase]:
            for repeat in range(1, args.repeats + 1):
                prefix = out / f"{prompt}-{repeat}"
                try:
                    run(prefix, folder / "store", f"{name}:latest", prompt, CONTEXT, args.observer)
                except Exception as error:
                    reason = {"model": name, "prompt": prompt, "repeat": repeat, "error": repr(error)}
                    errors.append(reason)
                    prefix.with_suffix(".error.json").write_text(json.dumps(reason, indent=2) + "\n")
                    print(reason, flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
