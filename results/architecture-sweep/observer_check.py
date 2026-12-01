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
    args = parser.parse_args()
    results = []
    for name in MODELS:
        folder = args.output / name
        folder.mkdir(parents=True)
        for pair in range(1, 4):
            modes = (("ordinary", None), ("observed", args.observer))
            for mode, observer in (modes if pair % 2 else reversed(modes)):
                prefix = folder / f"{pair}-{mode}"
                run(prefix, args.fixtures / name / "store", f"{name}:latest", PROMPT, CONTEXT, observer)
                result = prefix.with_suffix(".json")
                results.append({"model": name, "pair": pair, "mode": mode, "run": json.loads(result.read_bytes()),
                                "result_sha256": hash_file(result), "log_sha256": hash_file(prefix.with_suffix(".log"))})
    write_json(args.output / "observer-check.json", results)


if __name__ == "__main__":
    main()
