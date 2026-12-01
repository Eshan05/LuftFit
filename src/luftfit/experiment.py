"""Compare prefill memory forecasts against a generated MLX-LM checkpoint."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from .mlx_prefill import attention_graph_path


MIB = 1 << 20
OUTPUT_TOKENS = 4
TRIALS = 2
CASES = (
    ("hybrid-8k-step512", 1, 8193, 512),
    ("hybrid-8k-step2048", 1, 8193, 2048),
    ("hybrid-12k-b2-step512", 2, 12289, 512),
    ("hybrid-12k-b2-step2048", 2, 12289, 2048),
)
PROBE_CASES = (
    ("hybrid-10k-b2-step2048", 2, 10241, 2048),
    ("hybrid-9.5k-step1024", 1, 9729, 1024),
)
PROBE_BUDGETS = tuple(value * MIB for value in range(128, 897, 32))
FIXTURE = {
    "model_type": "gemma4_text",
    "hidden_size": 192,
    "intermediate_size": 384,
    "vocab_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": 1,
    "head_dim": 128,
    "global_head_dim": 512,
    "sliding_window": 512,
    "layer_types": ["sliding_attention", "full_attention"] * 2,
    "hidden_size_per_layer_input": 0,
    "num_kv_shared_layers": 0,
    "attention_k_eq_v": True,
    "max_position_embeddings": 16384,
    "torch_dtype": "bfloat16",  # Checkpoint metadata field used by the model ecosystem.
}


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def make_checkpoint(path: Path) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.gemma4_text import Model, ModelArgs

    model = Model(ModelArgs.from_dict(FIXTURE))
    mx.random.seed(63)
    weights = {}
    for name, param in tree_flatten(model.parameters()):
        if param.ndim >= 2:
            weight = mx.random.normal(param.shape, dtype=mx.bfloat16) * 0.015
        else:
            weight = mx.ones(param.shape, dtype=mx.bfloat16)
        mx.eval(weight)
        weights[name] = weight
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    write_json(path / "config.json", FIXTURE)


def checkpoint_metadata(path: Path) -> tuple[dict, int, dict]:
    config = (path / "config.json").read_bytes()
    with (path / "model.safetensors").open("rb") as source:
        size, = struct.unpack("<Q", source.read(8))
        header = source.read(size)
    tensors = [tensor for name, tensor in json.loads(header).items() if name != "__metadata__"]
    if any(tensor["dtype"] != "BF16" for tensor in tensors):
        raise ValueError("Expected BF16 checkpoint tensors")
    weights = sum(tensor["data_offsets"][1] - tensor["data_offsets"][0] for tensor in tensors)
    return json.loads(config), weights, {
        "config_sha256": sha256(config).hexdigest(),
        "safetensors_header_sha256": sha256(header).hexdigest(),
    }


def batch_attention_path(batch, heads, kv_heads, dim, queries, keys, window):
    import mlx.core as mx
    from mlx_lm.models.base import create_causal_mask

    q = mx.zeros((batch, heads, queries, dim), dtype=mx.bfloat16)
    k = mx.zeros((batch, kv_heads, keys, dim), dtype=mx.bfloat16)
    v = mx.zeros_like(k)
    mask = create_causal_mask(queries, offset=keys - queries, window_size=window,
                              left_padding=mx.zeros((batch,), dtype=mx.int32))
    output = mx.fast.scaled_dot_product_attention(q, k, v, mask=mask, scale=dim ** -0.5, stream=mx.gpu)
    return attention_graph_path(output)


def forecast(config, weights, batch, prompt, step):
    heads = config["num_attention_heads"]
    layers = [
        (config["num_key_value_heads"], config["head_dim"], config["sliding_window"])
        if kind == "sliding_attention" else
        (config["num_global_key_value_heads"], config["global_head_dim"], None)
        for kind in config["layer_types"]
    ]
    # Two BF16 tensors per layer. Sharing a K/V projection still creates separate cache tensors.
    row_bytes = [4 * batch * kv_heads * dim for kv_heads, dim, _ in layers]
    resident = weights + sum(size * (min(prompt, window) if window else prompt)
                             for size, (_, _, window) in zip(row_bytes, layers, strict=True))
    simultaneous_peak = {"bytes": weights}
    max_score = 0
    counts = Counter()
    for prefix in range(0, prompt - 1, step):
        queries = min(step, prompt - 1 - prefix)
        prior_rows = [min(prefix, window) if window else prefix for _, _, window in layers]
        prior_bytes = sum(size * count for size, count in zip(row_bytes, prior_rows, strict=True))
        paths = {}
        for index, (kv_heads, dim, window) in enumerate(layers):
            keys = queries + (min(prefix, window - 1) if window else prefix)
            signature = (kv_heads, dim, keys, window)
            if signature not in paths:
                paths[signature] = batch_attention_path(batch, heads, kv_heads, dim, queries, keys, window)
            path = paths[signature]
            counts[path] += 1
            live_kv = prior_bytes + (keys - prior_rows[index]) * row_bytes[index]
            score = 2 * batch * heads * queries * keys if path == "materialized" else 0
            max_score = max(max_score, score)
            total = weights + live_kv + score
            if total > simultaneous_peak["bytes"]:
                simultaneous_peak = {
                    "bytes": total, "layer": index, "chunk_tokens": queries, "prefix_tokens": prefix,
                    "key_tokens": keys, "path": path, "live_kv_bytes": live_kv, "score_bytes": score,
                }

    score_only = weights + max_score
    joint = simultaneous_peak["bytes"]
    budgets = {
        "below_resident": resident - MIB,
        "above_counted_buffers": max(joint, resident, score_only) + 32 * MIB,
        "roomy_control": 1024 * MIB,
    }
    if joint - resident >= 2 * MIB:
        budgets["resident_disagreement"] = (resident + joint) // 2
    if joint - max(resident, score_only) >= 2 * MIB:
        budgets["simultaneous_disagreement"] = (max(resident, score_only) + joint) // 2
    return {
        "resident_bytes": resident,
        "weights_and_scores_bytes": score_only,
        "simultaneous_peak": simultaneous_peak,
        "attention_paths": dict(counts),
        "budgets_bytes": budgets,
    }


def measure(checkpoint, case, output_tokens):
    command = [
        sys.executable, "-m", "luftfit.mlx_profile", "--checkpoint", str(checkpoint),
        "--batch", str(case["batch"]), "--prompt", str(case["prompt"]),
        "--prefill-step", str(case["prefill_step"]), "--output", str(output_tokens),
    ]
    run = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if run.returncode:
        raise RuntimeError(run.stderr or run.stdout)
    profile = json.loads(run.stdout)
    if profile["status"] != "completed" or profile["generated_tokens"] != case["batch"] * output_tokens:
        raise RuntimeError(f"Unexpected token count or status for {case['name']}")
    profile["checkpoint"] = "synthetic-hybrid"
    return profile


def run_experiment(directory: Path, *, selected_chunk: bool = False) -> None:
    import mlx.core as mx

    from .mlx_chunk_probe import probe_selected_chunks

    directory.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="luftfit-fixture-") as temp:
        checkpoint = Path(temp)
        make_checkpoint(checkpoint)
        config, weights, hashes = checkpoint_metadata(checkpoint)
        cases = [
            {"name": name, "batch": batch, "prompt": prompt, "prefill_step": step,
             "prediction": forecast(config, weights, batch, prompt, step)}
            for name, batch, prompt, step in (PROBE_CASES if selected_chunk else CASES)
        ]
        sources = ["experiment.py", "mlx_prefill.py", "mlx_profile.py", "macos_memory.py"]
        if selected_chunk:
            sources.append("mlx_chunk_probe.py")
            for case in cases:
                probes = probe_selected_chunks(checkpoint, case["batch"], case["prompt"], case["prefill_step"])
                prediction = case["prediction"]
                peak = max(prediction["resident_bytes"], prediction["simultaneous_peak"]["bytes"],
                           *(probe["active_peak_bytes"] for probe in probes))
                case["selected_chunk_probe"] = {"estimated_peak_bytes": peak, "chunks": probes}
                print(f"Probed {case['name']}", flush=True)
        device = mx.device_info()
        frozen = {
            "device": device["device_name"], "architecture": device["architecture"],
            "mlx": version("mlx"), "mlx_lm": version("mlx-lm"),
            "numpy": version("numpy"), "python": sys.version.split()[0],
            "output_tokens": OUTPUT_TOKENS, "trials": TRIALS,
            "weights_bytes": weights, "config": config, "checkpoint_hashes": hashes,
            "source_hashes": {
                name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in sources
            },
            "cases": cases,
        }
        if selected_chunk:
            frozen["selected_chunk_budgets_bytes"] = PROBE_BUDGETS
        freeze_file = directory / "forecast.json"
        write_json(freeze_file, frozen)
        trials = {}
        for case in cases:
            trials[case["name"]] = [measure(checkpoint, case, OUTPUT_TOKENS) for _ in range(TRIALS)]
            print(f"Measured {case['name']}", flush=True)
    captured = {"forecast_sha256": sha256(freeze_file.read_bytes()).hexdigest(), "trials": trials}
    write_json(directory / "measurements.json", captured)
    (directory / "report.md").write_text(render_report(directory))


def render_probe_results(rows, budgets):
    lines = [
        "## Experimental selected-chunk estimate", "",
        "The probe seeds synthetic KV state and measures selected chunks in fresh processes before full profiling. "
        "The estimate takes the highest probed peak or the baseline if it is higher. The baseline takes the higher "
        "of the weights-plus-KV and chunk estimates above.", "",
        "| Requests × prompt | Chunk | Baseline (MiB) | Probe estimate (MiB) | Measured peak (MiB) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    extra_exclusions = false_exclusions = 0
    baseline_errors, probe_errors = [], []
    for case, measured in rows:
        prediction = case["prediction"]
        baseline = max(prediction["resident_bytes"], prediction["simultaneous_peak"]["bytes"])
        probe = case["selected_chunk_probe"]["estimated_peak_bytes"]
        lines.append(
            f"| {case['batch']} × {case['prompt']:,} | {case['prefill_step']:,} | "
            f"{baseline / MIB:.1f} | {probe / MIB:.1f} | {measured / MIB:.1f} |"
        )
        baseline_errors.append(abs(baseline - measured) / measured)
        probe_errors.append(abs(probe - measured) / measured)
        extra_exclusions += sum(baseline <= budget < min(probe, measured) for budget in budgets)
        false_exclusions += sum(measured <= budget < probe for budget in budgets)
    lines.extend((
        "",
        f"Median absolute peak error was **{median(baseline_errors):.1%}** for the baseline and "
        f"**{median(probe_errors):.1%}** for the probe estimate. Across {len(rows) * len(budgets)} "
        f"budget comparisons, using the probe as a cutoff would give **{extra_exclusions}** additional "
        f"correct exclusions and **{false_exclusions}** false exclusions.",
        "",
        "These comparisons apply to active MLX memory on the generated hybrid fixture. "
        "The probe is a point estimate and does not issue a fit verdict.",
        "",
    ))
    return lines


def render_report(directory: Path) -> str:
    raw_forecast = (directory / "forecast.json").read_bytes()
    frozen = json.loads(raw_forecast)
    captured = json.loads((directory / "measurements.json").read_bytes())
    if captured["forecast_sha256"] != sha256(raw_forecast).hexdigest():
        raise ValueError("Measurements belong to a different frozen forecast")

    lines = [
        "# MLX prefill baseline", "",
        f"Apple {frozen['device'].removeprefix('Apple ')} with MLX {frozen['mlx']} and MLX-LM {frozen['mlx_lm']}. "
        "The runner generates a BF16 Gemma-style fixture with two full and two sliding-window layers. "
        f"Each case uses {frozen['trials']} fresh processes and generates {frozen['output_tokens']} tokens per request.",
        "",
        "The observed value is the higher MLX active-memory peak through the first generated token. "
        "The resident estimate counts weights plus KV at the end of the prompt. The chunk estimate counts live "
        "weights, KV rows, and one score tensor at each modeled attention call, then takes the maximum.",
        "",
        "| Requests × prompt | Chunk | Weights + KV (MiB) | Chunk estimate (MiB) | Measured peak (MiB) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    budgets = over_budget = additional = beyond_score_only = false_exclusions = undecided_over_budget = 0
    probe_rows = []
    for case in frozen["cases"]:
        profiles = captured["trials"][case["name"]]
        if len(profiles) != frozen["trials"] or any(
            profile["status"] != "completed"
            or profile["generated_tokens"] != case["batch"] * frozen["output_tokens"]
            or (profile["batch"], profile["prompt_tokens_per_request"], profile["prefill_step"])
            != (case["batch"], case["prompt"], case["prefill_step"])
            for profile in profiles
        ):
            raise ValueError(f"Measurements do not match {case['name']}")
        peak = max(profile["phases"]["prefill"]["mlx_allocator_peak_bytes"] for profile in profiles)
        if "selected_chunk_probe" in case:
            probe_rows.append((case, peak))
        prediction = case["prediction"]
        resident = prediction["resident_bytes"]
        joint = prediction["simultaneous_peak"]["bytes"]
        score_only = prediction["weights_and_scores_bytes"]
        lines.append(
            f"| {case['batch']} × {case['prompt']:,} | {case['prefill_step']:,} | "
            f"{resident / MIB:.1f} | {joint / MIB:.1f} | {peak / MIB:.1f} |"
        )
        for budget in prediction["budgets_bytes"].values():
            budgets += 1
            over_budget += peak > budget
            additional += resident <= budget < joint and peak > budget
            beyond_score_only += max(resident, score_only) <= budget < joint and peak > budget
            false_exclusions += peak <= budget < joint
            undecided_over_budget += joint <= budget < peak

    lines.extend((
        "",
        f"Across {budgets} comparison budgets, the chunk estimate correctly ruled out **{additional}** "
        "budgets above weights plus KV. "
        f"**{beyond_score_only}** were also above the weights-plus-scores estimate. "
        f"It made **{false_exclusions}** false exclusions and left **{undecided_over_budget} of {over_budget}** "
        "measured over-budget cases undecided.",
        "",
        "The budgets were frozen before profiling and applied to the recorded peaks. The runs had no imposed cap. "
        "The chunk estimate ends before generation priming and omits cache padding, overlapping copies, masks, "
        "projection buffers, and kernel workspace. Raw profiles include separate macOS process and paging measurements.",
        "",
    ))
    if probe_rows:
        lines.extend(render_probe_results(probe_rows, frozen["selected_chunk_budgets_bytes"]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output directory, or saved run directory with --report-only")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--report-only", action="store_true", help="Render the report from saved forecasts and profiles")
    modes.add_argument("--selected-chunk", action="store_true", help="Run the experimental selected-chunk comparison")
    args = parser.parse_args()
    if args.report_only:
        print(render_report(args.directory), end="")
    else:
        run_experiment(args.directory.resolve(), selected_chunk=args.selected_chunk)


if __name__ == "__main__":
    main()
