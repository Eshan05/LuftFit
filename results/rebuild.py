"""Regenerate derived study JSON and verify it against the published hashes."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def rebuild(directory):
    expected = {}
    for line in (HERE / "rebuild.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name] = digest
    pythonpath = [str(ROOT / "src")]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])
    env = os.environ | {"PYTHONPATH": os.pathsep.join(pythonpath)}

    def generate(name, *command, stdout=False):
        output = directory / name
        output.parent.mkdir(parents=True, exist_ok=True)
        if stdout:
            with output.open("xb") as target:
                subprocess.run([sys.executable, *command], cwd=ROOT, env=env, stdout=target, check=True)
        else:
            subprocess.run([sys.executable, *command, output], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, check=True)
        if sha256(output.read_bytes()).hexdigest() != expected.pop(name):
            raise SystemExit(f"Rebuilt digest differs for {name}")
        print(f"Verified {name}")

    sweep = HERE / "architecture-sweep"
    generate("architecture-sweep/comparison.json", sweep / "evaluate.py",
             sweep / "frozen.json", sweep / "observations.json")
    for name in ("clock-window", "marked-window"):
        study = sweep / "boundary-study" / name
        generate(f"architecture-sweep/boundary-study/{name}/comparison.json",
                 sweep / "boundary.py", "score", study / "frozen.json", study / "observations.json")

    qwen = HERE / "qwen3-plan"
    for round_number, suffix in (("1", ""), ("2", "-followup")):
        split_short = ("--split-short",) if suffix else ()
        generate(f"qwen3-plan/plan{suffix}.json", qwen / "fit_plan.py", qwen / f"calibration{suffix}.json",
                 *split_short, "--output")
        generate(f"qwen3-plan/comparison{suffix}.json", qwen / "score.py", "--round", round_number, "--output")

    generate("omni/measurements.json", HERE / "omni/summarize.py", "--output")
    generate("validation/inputs/dense-replay/budget-scorecard.json", HERE / "validation/score_dense_replay.py",
             stdout=True)

    optimizer = HERE / "optimizer"
    generate("optimizer/cost-128k/forecast.json", "-m", "luftfit.mlx_optimize",
             optimizer / "cost-128k/search.json", "--budget-mib", "4096", stdout=True)
    for name in ("heldout-smollm2", "heldout-qwen3"):
        study = optimizer / name
        generate(f"optimizer/{name}/audit.json", optimizer / "evaluate.py",
                 study / "frozen.json", study / "measurements.json")

    if expected:
        raise SystemExit(f"Missing rebuilt outputs: {', '.join(sorted(expected))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the regenerated JSON files")
    rebuild(parser.parse_args().output.resolve())
