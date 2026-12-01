"""Forecast first-token time and decode speed for dense MLX-LM checkpoints."""

import argparse
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

from .mlx_configurations import MIB
from .mlx_peak import _layout, estimate
from .operational_fit import positive_number


METRICS = ("first_response_seconds", "seconds_per_output_token")


def model_shape(raw):
    config, layout = _layout(raw)
    if config.get("quantization") or config.get("quantization_config"):
        raise ValueError("Synthetic layer timing requires unquantized weights")
    dtype = config.get("dtype") or config.get("torch_dtype") or raw.get("dtype") or raw.get("torch_dtype")
    if dtype not in ("bfloat16", "float16"):
        raise ValueError("Expected a floating-point BF16 or FP16 checkpoint config")
    return config, layout, dtype


def planned_bytes(config, layout, depth, workload):
    hidden, inner, vocab = (config[k] for k in ("hidden_size", "intermediate_size", "vocab_size"))
    q_width, kv_width = (heads * layout.head_dim for heads in (layout.query_heads, layout.kv_heads))
    projection = 2 * hidden * (q_width + kv_width) + 3 * hidden * inner
    norms_and_biases = 4 * hidden + 2 * layout.head_dim + q_width + 2 * kv_width
    embeddings = hidden * vocab * (1 if config.get("tie_word_embeddings", False) else 2)
    weights = 2 * (embeddings + hidden + depth * (projection + norms_and_biases))
    replay = estimate(config | {"num_hidden_layers": depth}, weights, attention="materialized", **workload)
    peak = max(phase["managed_peak_bytes"] for scenario in replay["scenarios"].values()
               for phase in scenario.values())
    return 2 * weights + peak  # Allow float32 weights during synthetic construction and casting.


def worker(spec):
    import mlx.core as mx
    from mlx_lm.utils import _get_classes

    from .mlx_profile import run

    config, _, dtype = model_shape(spec["config"])
    mx.random.seed(0)

    def make_synthetic(*_args, **_kwargs):
        model_class, args_class = _get_classes(config)
        model = model_class(args_class.from_dict(config))
        model.set_dtype(getattr(mx, dtype))
        mx.eval(model.parameters())
        return model, config

    workload = spec["workload"]
    result = run(Path("synthetic"), **workload, interval=0.010,
                 keep_samples=False, model_loader=make_synthetic)
    if result["status"] != "completed":
        raise RuntimeError(result["error"])
    prefill, decode = (result["phases"][key] for key in ("prefill", "decode"))
    return {
        "first_response_seconds": prefill["seconds"],
        "seconds_per_output_token": decode["seconds"] / decode["generated_tokens"],
        "environment": {key: result[key] for key in ("device", "mlx", "mlx_lm")} | {
            "os_version": platform.mac_ver()[0], "dtype": dtype,
        },
        "synthetic_process_peak_bytes": result["process_lifetime_high_water_bytes_at_benchmark_end"],
    }


def measure(config, workload, depths, samples, budget):
    config, layout, _ = model_shape(config)
    for depth in depths:
        if planned_bytes(config, layout, depth, workload) > budget:
            raise ValueError(f"Synthetic depth {depth} exceeds the probe memory budget")
    results = {depth: [] for depth in depths}
    for repeat in range(samples):
        for depth in depths if repeat % 2 == 0 else reversed(depths):
            spec = {"config": config | {"num_hidden_layers": depth}, "workload": workload}
            process = subprocess.run([sys.executable, "-m", __spec__.name, "_worker"],
                                     input=json.dumps(spec), capture_output=True, text=True, timeout=90)
            if process.returncode:
                raise RuntimeError(process.stderr.strip())
            results[depth].append(json.loads(process.stdout))
    environments = [item["environment"] for values in results.values() for item in values]
    if any(env != environments[0] for env in environments):
        raise ValueError("Probe environment changed during the run")
    return environments[0], results


def extrapolate(samples, target_depth, metric):
    shallow, deep = sorted(samples)[:2]
    low, high = (median(row[metric] for row in samples[depth]) for depth in (shallow, deep))
    if high <= low:
        return None
    return high + (target_depth - deep) * (high - low) / (deep - shallow)


def calibrate(configs, workloads, samples, budget):
    records = []
    for config in configs:
        config, layout, _ = model_shape(config)
        if layout.layers <= 4:
            raise ValueError("Calibration needs reference depth greater than four layers")
        for workload in workloads:
            environment, readings = measure(config, workload, (2, 4, layout.layers), samples, budget)
            if records and environment != records[0]["environment"]:
                raise ValueError("Calibration cases need a common device, dtype and runtime")
            records.append({"model_type": config["model_type"], "layers": layout.layers,
                            "workload": workload, "environment": environment, "readings": readings})
    factors = {}
    for metric in METRICS:
        ratios = []
        for row in records:
            point = extrapolate(row["readings"], row["layers"], metric)
            if point is not None:
                ratios.extend(item[metric] / point for item in row["readings"][row["layers"]])
        if not ratios:
            raise ValueError(f"No usable timing slopes for {metric}")
        factors[metric] = [min(1, *ratios), max(1, *ratios)]
    return {"environment": records[0]["environment"], "factors": factors, "calibration_cases": records}


def forecast_ranges(readings, depth, factors):
    def band(metric):
        if depth in readings:
            values = [row[metric] for row in readings[depth]]
            return min(values), median(values), max(values)
        point = extrapolate(readings, depth, metric)
        if point is None:
            return None
        lo, hi = factors[metric]
        if not all(map(positive_number, (lo, hi))) or not lo <= 1 <= hi:
            raise ValueError(f"Invalid calibration interval for {metric}")
        return lo * point, point, hi * point

    first, per_token = (band(metric) for metric in METRICS)
    return {"first_response_seconds": first,
            "decode_tokens_per_second": (tuple(1 / x for x in reversed(per_token))
                                         if per_token else None)}


def decide(ranges, max_first_response, min_decode_speed):
    first, decode = (ranges[key] for key in ("first_response_seconds", "decode_tokens_per_second"))
    if (first and first[0] > max_first_response) or (decode and decode[2] < min_decode_speed):
        return "forecast_misses_limits"
    if first and decode and first[2] <= max_first_response and decode[0] >= min_decode_speed:
        return "forecast_meets_limits"
    return "uncertain"


def forecast(config, workloads, calibration, samples, budget, max_first_response, min_decode_speed):
    config, layout, _ = model_shape(config)
    depths = (layout.layers,) if layout.layers <= 4 else (2, 4)
    cases = []
    for workload in workloads:
        environment, readings = measure(config, workload, depths, samples, budget)
        if environment != calibration["environment"]:
            raise ValueError("Use calibration for the probe's device, OS, dtype and runtime")
        ranges = forecast_ranges(readings, layout.layers, calibration["factors"])
        cases.append({"workload": workload, "ranges": ranges, "synthetic_readings": readings,
                      "decision": decide(ranges, max_first_response, min_decode_speed)})
    largest = {}
    for case in cases:
        workload = case["workload"]
        if case["decision"] == "forecast_meets_limits":
            step, prompt = workload["prefill_step"], workload["prompt"]
            largest[step] = max(largest.get(step, 0), prompt)
    return {"environment": calibration["environment"], "target_layers": layout.layers,
            "limits": {"max_first_response_seconds": max_first_response,
                       "min_aggregate_decode_tokens_per_second": min_decode_speed},
            "largest_forecast_passing_prompt_by_prefill_step": largest, "cases": cases}


def main():
    if sys.argv[1:] == ["_worker"]:
        print(json.dumps(worker(json.load(sys.stdin))))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("calibrate", "forecast"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, action="append", required=True)
        sub.add_argument("--prompt", type=int, action="append", required=True)
        sub.add_argument("--output", type=int, default=64)
        sub.add_argument("--batch", type=int, default=1)
        sub.add_argument("--prefill-step", type=int, action="append")
        sub.add_argument("--samples", type=int, default=3)
        sub.add_argument("--probe-budget-mib", type=int, default=1024)
        if name == "forecast":
            sub.add_argument("--calibration", type=Path, required=True)
            sub.add_argument("--max-first-response-seconds", type=float, required=True)
            sub.add_argument("--min-decode-tokens-per-second", type=float, required=True)
    args = parser.parse_args()
    steps = sorted(set(args.prefill_step or [512]))
    if min(*args.prompt, *steps, args.batch, args.samples, args.probe_budget_mib) < 1 or args.output < 2:
        parser.error("Use positive settings and reserve at least two output tokens")
    workloads = [{"prompt": prompt, "output": args.output, "batch": args.batch, "prefill_step": step}
                 for prompt in sorted(set(args.prompt)) for step in steps]
    try:
        configs = [json.loads(path.read_bytes()) for path in args.config]
        budget = args.probe_budget_mib * MIB
        for raw in configs:
            config, _, _ = model_shape(raw)
            if config.get("max_position_embeddings", float("inf")) < max(args.prompt) + args.output:
                raise ValueError("Prompt plus output reserve exceeds the supported checkpoint context")
        if args.command == "calibrate":
            report = calibrate(configs, workloads, args.samples, budget)
        else:
            limits = args.max_first_response_seconds, args.min_decode_tokens_per_second
            if len(configs) != 1 or not all(map(positive_number, limits)):
                raise ValueError("Expected one checkpoint config and positive latency and speed limits")
            calibration = json.loads(args.calibration.read_bytes())
            report = forecast(configs[0], workloads, calibration, args.samples, budget, *limits)
        print(json.dumps(report, indent=2))
    except (OSError, KeyError, ValueError, RuntimeError, TypeError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
