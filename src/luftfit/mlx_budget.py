"""Calibrate and check a batch against a 1 GiB macOS process-memory budget."""

import argparse
import json
import math
import platform
import re
import subprocess
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from .spec import ModelSpec


SPEC = ModelSpec(layers=6, d_model=384, n_heads=6, n_kv_heads=2, d_ff=1024, vocab=4096)
MIB = 1 << 20
BUDGET_MIB = 1024
EXTRA_MARGIN_MIB = 32
CALIBRATION = ((128, 8), (128, 16), (512, 1), (512, 2), (512, 3))


def measure_memory(seq: int, batch: int, dtype: str, *, load_only: bool = False) -> dict[str, float]:
    payload = json.dumps({"spec": asdict(SPEC), "batch": batch, "seq": seq, "dtype": dtype,
                          "load_only": load_only})
    command = ["/usr/bin/time", "-l", sys.executable, "-m", "luftfit.mlx_measure", payload]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if result.returncode:
        phase = "Startup" if load_only else f"Prefill for {seq} tokens and batch {batch}"
        raise RuntimeError(f"{phase} failed at {dtype}.\n{result.stderr.strip()}")
    # Darwin reports this counter in bytes and accounts for unified memory used by the process.
    footprint = re.search(r"^\s*(\d+)\s+peak memory footprint\s*$", result.stderr, re.MULTILINE)
    if footprint is None:
        raise RuntimeError("macOS time did not report the peak process memory footprint")
    peaks = {key.removesuffix("_bytes") + "_mib": value / MIB
             for key, value in json.loads(result.stdout).items()}
    peaks["process_peak_mib"] = int(footprint.group(1)) / MIB
    return peaks


def measure_peak_mib(seq: int, batch: int, dtype: str) -> float:
    return measure_memory(seq, batch, dtype)["process_peak_mib"]


def features(seq: int, batch: int) -> tuple[float, float, float]:
    score_mib = 4 * batch * SPEC.n_heads * seq**2 / MIB
    return (1.0, batch * seq / 1024, score_mib)


def resident_mib(seq: int, batch: int, dtype: str) -> float:
    return (SPEC.weight_bytes(dtype) + SPEC.kv_bytes(batch, seq, dtype)) / MIB


def recommend(seq: int, dtype: str) -> dict:
    startup = measure_memory(seq, 1, dtype, load_only=True)
    calibration = [
        {"seq": length, "batch": batch, "peak_mib": measure_peak_mib(length, batch, dtype)}
        for length, batch in CALIBRATION
    ]
    design = np.array([features(length, batch) for length, batch in CALIBRATION])
    overhead = np.array([
        row["peak_mib"] - resident_mib(row["seq"], row["batch"], dtype) for row in calibration
    ])
    coefficients = np.linalg.lstsq(design, overhead, rcond=None)[0]
    if not np.all(np.isfinite(coefficients)) or np.any(coefficients[1:] < 0):
        raise RuntimeError("Calibration could not fit a memory allowance that grows with the workload")
    underestimates = overhead - design @ coefficients
    margin_mib = float(max(0, underestimates.max()) + EXTRA_MARGIN_MIB)

    def guarded_peak(batch: int) -> float:
        return float(resident_mib(seq, batch, dtype) + np.dot(features(seq, batch), coefficients) + margin_mib)

    fixed_mib = guarded_peak(0)
    per_batch_mib = guarded_peak(1) - fixed_mib
    estimated_batch = max(0, math.floor((BUDGET_MIB - fixed_mib) / per_batch_mib))

    verification = []
    batch = estimated_batch
    while batch > 0:
        readings = [measure_memory(seq, batch, dtype) for _ in range(2)]
        peaks = [run["process_peak_mib"] for run in readings]
        verification.append({
            "batch": batch,
            "peaks_mib": peaks,
            "prefill_mlx_peaks_mib": [run["prefill_mlx_peak_mib"] for run in readings],
        })
        if max(peaks) <= BUDGET_MIB:
            break
        batch //= 2

    return {
        "dtype": dtype,
        "seq": seq,
        "budget_mib": BUDGET_MIB,
        "margin_mib": margin_mib,
        "estimated_batch": estimated_batch,
        "recommended_batch": batch or None,
        "startup": startup,
        "calibration": calibration,
        "verification": verification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, required=True, help="Prompt tokens per request")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()
    if args.seq < 1:
        parser.error("--seq must be positive")
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("This MLX memory measurement requires Apple silicon macOS")
    try:
        mlx_version = version("mlx")
        result = recommend(args.seq, args.dtype)
    except PackageNotFoundError:
        parser.exit(1, "Install LuftFit with the mlx extra to run the calibration.\n")
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"mlx_version": mlx_version, "model_spec": asdict(SPEC), **result}, indent=2))


if __name__ == "__main__":
    main()
