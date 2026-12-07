"""Compare explicit MLX-LM inference configurations before or after profiling."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from . import mlx_kv, mlx_peak
from .spec import DTYPE_BYTES


MIB = 1 << 20


@dataclass(frozen=True)
class Variant:
    config: dict
    weights: int
    kv_dtype: str
    checkpoint: Path | None


@dataclass(frozen=True)
class Case:
    name: str
    variant: str
    prompt: int
    output: int = 128
    batch: int = 1
    prefill_step: int = 2048
    clear_cache_after_prefill: bool = False
    single_request: bool = False
    kv_bits: int | None = None
    kv_group_size: int = 64
    quantized_kv_start: int = 5000

    @property
    def single(self):
        return self.single_request or self.kv_bits is not None

    @property
    def workload(self):
        return {
            "variant": self.variant, "prompt": self.prompt, "output": self.output, "batch": self.batch,
            "generation_path": "single" if self.single else "batch", "kv_bits": self.kv_bits,
            "kv_group_size": self.kv_group_size if self.kv_bits is not None else None,
            "quantized_kv_start": self.quantized_kv_start if self.kv_bits is not None else None,
        }


def load_manifest(path):
    manifest = json.loads(path.read_bytes())
    return parse_manifest(manifest, path.parent)


def load_variants(manifest, directory):
    variants = {}
    for name, entry in manifest["variants"].items():
        checkpoint = (directory / entry["checkpoint"]).resolve() if "checkpoint" in entry else None
        config = json.loads((directory / entry["config"]).read_bytes())
        if entry["weight_bytes"] < 1 or entry["kv_dtype"] not in mlx_kv.DTYPES:
            raise ValueError(f"{name}: expected positive weight bytes and a supported KV dtype")
        variants[name] = Variant(config, entry["weight_bytes"], entry["kv_dtype"], checkpoint)
    return variants


def validate_cases(cases, variants):
    if not cases or len({case.name for case in cases}) != len(cases):
        raise ValueError("Supply at least one case with distinct names")
    for case in cases:
        if case.variant not in variants or min(case.prompt, case.output, case.batch, case.prefill_step) < 1:
            raise ValueError(f"{case.name}: expected a known variant and positive token and batch sizes")
        if case.single and case.batch != 1:
            raise ValueError(f"{case.name}: the stock single-request and quantized KV path requires batch 1")
        if case.kv_bits is not None and (case.kv_bits not in mlx_kv.AFFINE_BITS
                                       or case.kv_group_size not in mlx_kv.GROUP_SIZES
                                       or case.quantized_kv_start < 0):
            raise ValueError(f"{case.name}: invalid affine KV format or conversion threshold")
        config = variants[case.variant].config
        context = config.get("text_config", config).get("max_position_embeddings")
        if context and case.prompt + case.output > context:
            raise ValueError(f"{case.name}: prompt plus output reserve exceeds the checkpoint context ({context})")
    return cases


def parse_manifest(manifest, directory):
    variants = load_variants(manifest, directory)
    cases = [Case(**(manifest.get("defaults", {}) | item)) for item in manifest["cases"]]
    return validate_cases(cases, variants), variants


def check_checkpoint(name, variant):
    shards = sorted(variant.checkpoint.glob("model*.safetensors")) if variant.checkpoint else []
    if not shards:
        raise ValueError(f"{name}: measurement requires an existing local checkpoint")
    if json.loads((variant.checkpoint / "config.json").read_bytes()) != variant.config:
        raise ValueError(f"{name}: local checkpoint config differs from the forecast config")
    weight_bytes = 0
    for shard in shards:
        with shard.open("rb") as source:
            header_size = int.from_bytes(source.read(8), "little")
        payload = shard.stat().st_size - 8 - header_size
        if header_size < 2 or payload < 1:
            raise ValueError(f"{name}: invalid safetensors header in {shard.name}")
        weight_bytes += payload
    if weight_bytes != variant.weights:
        raise ValueError(f"{name}: local tensor payload is {weight_bytes} bytes; forecast used {variant.weights}")


def weight_and_kv(case, variant):
    if case.kv_bits is not None:
        cache = mlx_kv.estimate(
            variant.config, prompt=case.prompt, output=case.output, prefill_step=case.prefill_step,
            dtype=variant.kv_dtype, bits=case.kv_bits, group_size=case.kv_group_size,
            quantized_kv_start=case.quantized_kv_start,
        )
        return {
            "weights_bytes": variant.weights, "conversion": cache["conversion"],
            "full_attention_cache": {phase: cache[phase] for phase in ("prefill", "decode")},
        }
    layout = mlx_kv.KVLayout.from_config(variant.config)
    row_bytes = 2 * case.batch * layout.layers * layout.kv_heads * layout.head_dim * DTYPE_BYTES[variant.kv_dtype]
    # Each step retains at least the live rows. The dense batch replay below
    # separately models physical cache capacity, copies, and intermediate buffers.
    return {
        "weights_bytes": variant.weights, "full_attention_kv_bytes_per_token": row_bytes,
        "prefill_live_full_attention_kv_bytes": row_bytes * case.prompt,
        "requested_end_live_full_attention_kv_bytes": row_bytes * (case.prompt + case.output),
    }


def estimate_case(case, variant):
    result = {"settings": asdict(case), "process_budget_status": "unverified", "weights_bytes": variant.weights}
    try:
        result["weight_and_kv"] = weight_and_kv(case, variant)
    except (KeyError, ValueError) as error:
        result["cache_estimate_unavailable"] = str(error)
    # The dense peak model describes BatchGenerator with BF16 weights and KV.
    if case.single or variant.kv_dtype != "bfloat16":
        result["peak_estimate_unavailable"] = "Dense BF16 peak replay requires BatchGenerator with floating-point KV"
        return result
    try:
        replay = mlx_peak.estimate(variant.config, variant.weights, prompt=case.prompt, output=case.output,
                                   batch=case.batch, prefill_step=case.prefill_step,
                                   clear_after_prefill=case.clear_cache_after_prefill)
    except (KeyError, ValueError) as error:
        result["peak_estimate_unavailable"] = str(error)
    else:
        result["mlx_allocator_scenarios"] = replay["scenarios"]
    return result


def measure_case(case, checkpoint, timeout):
    command = [sys.executable, "-m", "luftfit.mlx_profile", "--checkpoint", str(checkpoint),
               "--prompt", str(case.prompt), "--output", str(case.output), "--batch", str(case.batch),
               "--prefill-step", str(case.prefill_step)]
    if case.clear_cache_after_prefill:
        command.append("--clear-cache-after-prefill")
    if case.single:
        command.append("--single-request")
    if case.kv_bits is not None:
        command.extend(["--kv-bits", str(case.kv_bits), "--kv-group-size", str(case.kv_group_size),
                        "--quantized-kv-start", str(case.quantized_kv_start)])
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "failed", "error": f"Timed out after {timeout} seconds"}
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"status": "failed", "error": completed.stderr.strip() or "Profiler returned no JSON"}


def summarize_trials(case, trials, budget, decode_budget):
    if any(trial.get("status") != "completed" for trial in trials):
        return {"status": "unverified", "trials": trials}
    if case.kv_bits is not None and any(not trial.get("quantized_kv_layers") for trial in trials):
        return {"status": "unverified", "reason": "KV conversion was not reached", "trials": trials}
    high_water = max(trial["process_lifetime_high_water_bytes_at_benchmark_end"] for trial in trials)
    prefill = [trial["phases"]["prefill"] for trial in trials]
    decode = [trial["phases"].get("decode", {}) for trial in trials]
    sustained = [phase.get("process_footprint_p95_bytes") for phase in decode]
    p95 = max(sustained) if all(value is not None for value in sustained) else None
    speeds = [phase.get("generated_tokens_per_second") for phase in decode]
    status = "fits_measured_budget"
    if high_water > budget or (decode_budget is not None and p95 is not None and p95 > decode_budget):
        status = "exceeds_measured_budget"
    elif decode_budget is not None and p95 is None:
        status = "unverified"
    return {
        "status": status, "process_peak_bytes": high_water, "decode_process_p95_bytes": p95,
        "prefill_mlx_active_peak_bytes": max(phase["mlx_allocator_peak_bytes"] for phase in prefill),
        "median_first_response_seconds": median(phase["seconds"] for phase in prefill),
        "median_decode_tokens_per_second": median(speeds) if all(speed is not None for speed in speeds) else None,
        "trials": trials,
    }


def recommend(cases, measurements):
    groups = {}
    for case in cases:
        workload = case.workload
        group = groups.setdefault(tuple(workload.values()), {"workload": workload, "fits": []})
        reading = measurements[case.name]
        if reading["status"] == "fits_measured_budget":
            group["fits"].append(case.name)

    def cost(name):
        entry = measurements[name]
        return (entry["median_first_response_seconds"],
                -(entry["median_decode_tokens_per_second"] or 0), entry["process_peak_bytes"])

    def dominates(left, right):
        pairs = list(zip(cost(left), cost(right), strict=True))
        return all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)

    for group in groups.values():
        fits = group["fits"]
        group["fastest_first_response"] = min(fits, key=cost, default=None)
        group["pareto_optimal"] = [name for name in fits if not any(dominates(other, name) for other in fits)]
    return list(groups.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--budget-mib", type=int, required=True, help="Whole-process working memory budget")
    parser.add_argument("--decode-p95-budget-mib", type=int)
    parser.add_argument("--measure", action="store_true", help="Profile existing local checkpoints")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--freeze", type=Path, help="Write metadata estimates before running local verification")
    args = parser.parse_args()
    if min(args.budget_mib, args.trials, args.timeout_seconds) < 1 or (
        args.decode_p95_budget_mib is not None and args.decode_p95_budget_mib < 1
    ):
        parser.error("Budgets, trials, and timeout must be positive")
    try:
        cases, variants = load_manifest(args.manifest)
        if args.measure:
            for name in sorted({case.variant for case in cases}):
                check_checkpoint(name, variants[name])
        budget = args.budget_mib * MIB
        decode_budget = args.decode_p95_budget_mib * MIB if args.decode_p95_budget_mib is not None else None
        report = {
            "runtime": "MLX-LM", "process_budget_bytes": budget, "decode_p95_budget_bytes": decode_budget,
            "estimates": {case.name: estimate_case(case, variants[case.variant]) for case in cases},
        }
        if args.freeze is not None:
            with args.freeze.open("x") as destination:
                destination.write(json.dumps(report, indent=2) + "\n")
        if args.measure:
            trials = {case.name: [] for case in cases}
            for repeat in range(args.trials):
                # Rotate order so each configuration experiences different positions in the sweep.
                offset = repeat % len(cases)
                for case in cases[offset:] + cases[:offset]:
                    trials[case.name].append(measure_case(case, variants[case.variant].checkpoint, args.timeout_seconds))
            measurements = {case.name: summarize_trials(case, trials[case.name], budget, decode_budget)
                            for case in cases}
            report.update(measurements=measurements, recommendations=recommend(cases, measurements))
        print(json.dumps(report, indent=2))
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
