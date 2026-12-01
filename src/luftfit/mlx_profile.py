"""Profile startup, prefill and decode memory with an existing local MLX checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sys
from threading import Event
from time import monotonic

from .macos_memory import MacMemory


@dataclass(frozen=True)
class Sample:
    seconds: float
    footprint: int
    process_high_water: int
    mlx_active: int
    mlx_cache: int
    pressure: int | None


def summarize(samples: list[Sample]) -> dict:
    """Estimate time-weighted usage from samples, with no weight on the end sample."""
    spans = [right.seconds - left.seconds for left, right in zip(samples, samples[1:])]
    duration = sum(spans)

    def p95(readings):
        if len(samples) < 3 or duration <= 0:
            return None
        weighted = sorted(zip(readings, spans))
        elapsed = 0.0
        for memory, span in weighted:
            elapsed += span
            if elapsed >= duration * 0.95:
                return memory
        raise ValueError("Sample intervals do not cover the requested percentile")

    footprints = [sample.footprint for sample in samples]
    active = [sample.mlx_active for sample in samples]
    first, last = samples[0], samples[-1]
    exact_peak = last.process_high_water if last.process_high_water > first.process_high_water else None
    return {
        "seconds": duration,
        "samples": len(samples),
        "max_sample_gap_seconds": max(spans, default=0.0),
        "process_footprint_p95_bytes": p95(footprints),
        "process_footprint_sampled_peak_bytes": max(footprints),
        "process_footprint_phase_high_water_bytes": exact_peak,
        "process_lifetime_high_water_bytes_at_end": last.process_high_water,
        "mlx_active_p95_bytes": p95(active),
        "mlx_active_sampled_peak_bytes": max(active),
        "mlx_cache_sampled_peak_bytes": max(sample.mlx_cache for sample in samples),
        "host_warning_or_critical_sampled_seconds": (
            sum(span for sample, span in zip(samples, spans) if sample.pressure in (2, 4))
            if all(sample.pressure is not None for sample in samples[:-1]) else None
        ),
    }


@contextmanager
def sample_phase(mx, memory: MacMemory, interval: float, result: dict, keep_samples: bool):
    def sample():
        footprint, high_water = memory.process()
        return Sample(monotonic(), footprint, high_water, mx.get_active_memory(),
                      mx.get_cache_memory(), memory.pressure())

    def poll():
        while not stop.wait(interval):
            samples.append(sample())

    mx.reset_peak_memory()
    paging_before = asdict(memory.paging())
    samples = [sample()]
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        sampler = executor.submit(poll)
        try:
            yield
        finally:
            stop.set()
            sampler.result()
            samples.append(sample())
            peak = mx.get_peak_memory()
            paging_after = asdict(memory.paging())
            result.update(summarize(samples))
            result["mlx_allocator_peak_bytes"] = max(peak, result["mlx_active_sampled_peak_bytes"])
            result["host_paging_delta_pages"] = {
                metric: paging_after[metric] - before for metric, before in paging_before.items()
            }
            if keep_samples:
                start = samples[0].seconds
                result["trace"] = [asdict(item) | {"seconds": item.seconds - start} for item in samples]


def run(checkpoint: Path, prompt: int, output: int, batch: int, prefill_step: int,
        interval: float, keep_samples: bool, *, clear_cache_after_prefill: bool = False) -> dict:
    import mlx.core as mx
    import numpy as np
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.utils import load_model

    memory = MacMemory()
    mx.set_default_device(mx.gpu)
    info = mx.device_info()
    phases = {}
    result = {
        "device": info["device_name"],
        "host_page_size_bytes": os.sysconf("SC_PAGESIZE"),
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
        "checkpoint": str(checkpoint),
        "batch": batch,
        "prompt_tokens_per_request": prompt,
        "requested_output_tokens_per_request": output,
        "prefill_step": prefill_step,
        "sample_interval_seconds": interval,
        "prompt_source": "random token IDs",
        "status": "completed",
        "phases": phases,
    }
    generator = None
    phase = "startup"
    try:
        phases[phase] = {}
        with sample_phase(mx, memory, interval, phases[phase], keep_samples):
            model, config = load_model(checkpoint, lazy=False, strict=True)
            mx.synchronize()

        text_config = config.get("text_config", config)
        result["configured_context_tokens"] = text_config.get("max_position_embeddings")
        # Prepare synthetic input outside the timing of model execution.
        vocab = text_config["vocab_size"]
        ids = np.random.default_rng(0).integers(1, vocab, (batch, prompt)).tolist()

        def generate_step():
            prompt_updates, responses = generator.next()
            if not prompt_updates and not responses:
                raise RuntimeError("Generation stopped with requests still active")
            for response in responses:
                generated[response.uid] += 1
                if response.finish_reason:
                    live.remove(response.uid)
            return len(responses)

        phase = "prefill"
        phases[phase] = {}
        with sample_phase(mx, memory, interval, phases[phase], keep_samples):
            generator = BatchGenerator(model, max_tokens=output, prefill_batch_size=batch,
                                       completion_batch_size=batch, prefill_step_size=prefill_step)
            live = set(generator.insert(ids))
            generated = dict.fromkeys(live, 0)
            # Keep first-token latency in prefill, including generation priming.
            while not generate_step():
                pass
            mx.synchronize(generator.stream)
        first_tokens = sum(generated.values())
        phases[phase]["generated_tokens"] = first_tokens

        if live:
            before = mx.get_cache_memory()
            if clear_cache_after_prefill:
                mx.clear_cache()
            result["decode_entry"] = {
                "clear_cache": clear_cache_after_prefill,
                "mlx_active_bytes": mx.get_active_memory(),
                "mlx_cache_before_bytes": before,
                "mlx_cache_after_bytes": mx.get_cache_memory(),
            }
            phase = "decode"
            phases[phase] = {}
            with sample_phase(mx, memory, interval, phases[phase], keep_samples):
                while live:
                    generate_step()
                mx.synchronize(generator.stream)
            decoded = sum(generated.values()) - first_tokens
            phases[phase]["generated_tokens"] = decoded
            duration = phases[phase]["seconds"]
            phases[phase]["generated_tokens_per_second"] = decoded / duration if duration > 0 else None
        result["generated_tokens"] = sum(generated.values())
        if result["generated_tokens"] != batch * output:
            raise RuntimeError("Generation ended before reaching the requested token count")
    except (RuntimeError, MemoryError, OSError) as error:
        result.update(status="failed", failed_phase=phase, error=str(error))
    finally:
        if generator is not None:
            generator.close()
    result["process_lifetime_high_water_bytes_at_benchmark_end"] = memory.process()[1]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Existing local model directory")
    parser.add_argument("--prompt", type=int, required=True, help="Number of input tokens per request")
    parser.add_argument("--output", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--prefill-step", type=int, default=512)
    parser.add_argument("--sample-ms", type=float, default=10)
    parser.add_argument("--trace", action="store_true", help="Include individual memory samples")
    parser.add_argument("--clear-cache-after-prefill", action="store_true",
                        help="Release reusable MLX buffers after the first generated token")
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("This benchmark requires Apple silicon macOS")
    if min(args.prompt, args.output, args.batch, args.prefill_step) < 1:
        parser.error("Prompt, output, batch and prefill step must be positive")
    if not math.isfinite(args.sample_ms) or args.sample_ms <= 0:
        parser.error("Sampling interval must be positive and finite")
    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / "config.json").is_file() or not any(checkpoint.glob("model*.safetensors")):
        parser.error("Pass an existing model directory containing config.json and model safetensors")
    try:
        result = run(checkpoint, args.prompt, args.output, args.batch, args.prefill_step,
                     args.sample_ms / 1000, args.trace,
                     clear_cache_after_prefill=args.clear_cache_after_prefill)
    except ImportError as error:
        parser.exit(1, f"This benchmark needs MLX LM and NumPy. {error}\n")
    print(json.dumps(result, indent=2))
    if result["status"] != "completed":
        parser.exit(1)


if __name__ == "__main__":
    main()
