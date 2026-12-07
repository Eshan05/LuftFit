"""Adapt the pinned Ollama estimator to accept an archived manifest and config."""

import argparse
import hashlib
from pathlib import Path

SOURCE_SHA256 = "87f9a703fdd9babe937ed6f05891bb6e0bc1ae254d430921d19e38b6268c1d05"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        parser.error("source must be the Ollama estimate.go revision linked in the study")

    # Replace the registry lookup with the harness's local manifest type.
    source = raw.decode().replace("package mlxrunner", "package main", 1)
    source = source.replace('\t"github.com/ollama/ollama/manifest"\n', "")
    source = source.replace('\t"github.com/ollama/ollama/types/model"\n', "")
    wrapper = source.index("// PredictMemory estimates")
    estimator = source.index("func predictMemory(", wrapper)
    source = source[:wrapper] + source[estimator:]
    source = source.replace("*manifest.Manifest", "*Manifest")
    with args.destination.open("x") as output:
        output.write(source)


if __name__ == "__main__":
    main()
