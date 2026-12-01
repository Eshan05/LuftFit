"""Check that every validation summary has its archived source input."""

from hashlib import sha256
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    validation = root / "results/validation"
    expected = {}
    for summary in sorted(validation.glob("*.json")):
        for name, digest in json.loads(summary.read_bytes())["source_sha256"].items():
            expected[summary.stem, name] = digest

    manifest = json.loads((validation / "inputs/manifest.json").read_bytes())
    for row in manifest:
        key = (row["study"], row["input"])
        if expected.pop(key, None) != row["original_sha256"]:
            raise SystemExit(f"Unexpected source digest for {key}")
        source = root / row["path"]
        if sha256(source.read_bytes()).hexdigest() != row["published_sha256"]:
            raise SystemExit(f"Archived input digest differs for {row['path']}")
    if expected:
        raise SystemExit(f"Missing archived inputs: {sorted(expected)}")
    print(f"Verified {len(manifest)} archived validation inputs.")


if __name__ == "__main__":
    main()
