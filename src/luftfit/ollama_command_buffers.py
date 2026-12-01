"""Construct a sequence of Metal buffer bindings for Ollama text prefill."""

import argparse
import json
from pathlib import Path

from .mlx_command_buffers import Buffer, Dispatch, replay
from .ollama_peak import PREFILL_STEP, _attention_geometry, _layout, _next_cache


class _Forward:
    def __init__(self, queries, nvfp4, projection_modes):
        self.buffers = []
        self.dispatches = []
        self.queries = queries
        self.default_mode = "nvfp4" if nvfp4 else "bf16"
        self.projection_modes = projection_modes

    def buffer(self, elements, itemsize=2, resident=False):
        index = len(self.buffers)
        self.buffers.append(Buffer(elements, itemsize, resident))
        return index

    def compute(self, elements, *inputs, donate=False):
        result = self.buffer(elements)
        self.dispatches.append(Dispatch(inputs, result, donation_candidates=inputs if donate else ()))
        return result

    def linear(self, value, in_width, out_width, projection):
        matrix = in_width * out_width
        mode = self.projection_modes.get(projection, self.default_mode)
        if mode == "nvfp4" and in_width % 16 == 0:
            # Eight 4-bit values per uint32, one byte scale per 16 values.
            weights = (self.buffer(matrix // 8, 4, True), self.buffer(matrix // 16, 1, True))
        elif mode == "mxfp8" and in_width % 32 == 0:
            weights = (self.buffer(matrix // 4, 4, True), self.buffer(matrix // 32, 1, True))
        elif mode == "bf16":
            weights = (self.buffer(matrix, 2, True),)
        else:
            raise ValueError(f"Unsupported or misaligned storage for {projection} ({mode})")
        return self.compute(self.queries * out_width, value, *weights)

    def rotary(self, value, heads, dim, family):
        size = self.queries * heads * dim
        # Qwen3 normalizes before transposing, LFM3 after transposing, and
        # Llama rotates the transposed projection without Q/K normalization.
        if family != "llama":
            value = self.compute(size, value, donate=family == "qwen3")
        contiguous = family == "lfm3" or min(heads, self.queries) == 1
        return self.compute(size, value, donate=contiguous)


def estimate(config: dict, weight_bytes: int, *, prompt: int, nvfp4: bool, ops_limit: int,
             elements_limit_mib: int, projection_modes: dict[str, str] | None = None) -> dict:
    """Evaluate completion scenarios with optional per-projection storage modes."""
    config = config.get("text_config", config)
    layers, gated = _layout(config)
    family = config["model_type"]
    width, ffn_width = config["hidden_size"], config["intermediate_size"]
    heads, kv_heads, dim = _attention_geometry(config)
    kv_width = kv_heads * dim
    window = config.get("sliding_window", 0)
    conv_tail = (config.get("conv_L_cache", 1) - 1) * width
    if not 2 <= prompt <= config["max_position_embeddings"] or weight_bytes < 1:
        raise ValueError("Invalid prompt length or loaded weight bytes")
    caches = [0] * len(layers)
    peaks = {}
    modes = projection_modes or {}
    for offset in range(0, prompt - 1, PREFILL_STEP):
        queries = min(PREFILL_STEP, prompt - 1 - offset)
        forward = _Forward(queries, nvfp4, modes)
        retained = set()
        hidden = queries * width
        tokens = forward.buffer(queries, 4)
        embedding = forward.buffer(config["vocab_size"] * width, 2, True)
        residual = forward.compute(hidden, embedding, tokens)
        for layer, kind in enumerate(layers):
            last = layer == len(layers) - 1
            old = caches[layer]
            new, pad, replace = _next_cache(kind, old, offset, queries, 4 * kv_width,
                                             window, 2 * conv_tail)
            caches[layer] = new
            normal = forward.compute(hidden, residual)
            if kind == "conv":
                previous = forward.buffer(conv_tail)
                bcx = forward.linear(normal, width, 3 * width, "in_proj")
                product = forward.compute(hidden, bcx)
                joined = forward.compute(hidden + conv_tail, previous, product)
                retained.add(forward.compute(conv_tail, joined))
                if last:
                    continue
                convolution = forward.compute(hidden, joined)
                mixed = forward.linear(forward.compute(hidden, bcx, convolution, donate=True),
                                       width, width, "out_proj")
            else:
                projected = [forward.linear(normal, width, kv_width, name) for name in ("k_proj", "v_proj")]
                projected[0] = forward.rotary(projected[0], kv_heads, dim, family)
                updated = []
                for kv in projected:
                    previous = (forward.buffer(old // 4),) if old else ()
                    if kind == "sliding_attention" and queries > 1:
                        target = forward.compute(new // 4, *previous, kv) if old else kv
                    else:
                        if pad:
                            # Zero extension and concatenate are separate dispatches.
                            extension = forward.compute(pad // 4)
                            target = forward.compute(new // 4, *previous, extension)
                        else:
                            target = previous[0] if old and not replace else forward.compute(new // 4, *previous)
                        # Treat the slice update as a donated write into the target.
                        forward.dispatches.append(Dispatch((target, kv), target, allocates=False))
                    updated.append(target)
                retained.update(updated)
                if last:
                    continue
                q = forward.linear(normal, width, heads * dim, "q_proj")
                q = forward.rotary(q, heads, dim, family)
                attention = forward.compute(queries * heads * dim, q, *updated)
                if gated:
                    gate = forward.linear(normal, width, heads, "attention_gate")
                    gate = forward.compute(queries * heads, gate, donate=True)
                    attention = forward.compute(queries * heads * dim, attention, gate)
                mixed = forward.linear(attention, heads * dim, width, "o_proj")
            if gated and config.get("use_sandwich_norm"):
                mixed = forward.compute(hidden, mixed, donate=True)
            residual = forward.compute(hidden, residual, mixed, donate=True)
            normal = forward.compute(hidden, residual)
            gate = forward.linear(normal, width, ffn_width, "gate_proj")
            up = forward.linear(normal, width, ffn_width, "up_proj")
            # The compiled SwiGLU output can use a uniquely owned input.
            product = forward.compute(queries * ffn_width, gate, up, donate=True)
            down = forward.linear(product, ffn_width, width, "down_proj")
            if gated and config.get("use_sandwich_norm"):
                down = forward.compute(hidden, down, donate=True)
            residual = forward.compute(hidden, residual, down, donate=True)

        chunk = replay(forward.buffers, forward.dispatches, retained, ops_limit=ops_limit,
                       elements_limit_mib=elements_limit_mib)
        for key in ("completed_on_submit_peak_bytes", "scheduler_queue_peak_bytes"):
            active = weight_bytes + chunk[key]
            if key not in peaks or active > peaks[key]["bytes"]:
                peaks[key] = {"bytes": active, "chunk_end_tokens": offset + queries,
                              "command_buffers_in_chunk": chunk["command_buffers"]}
    return peaks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weight-bytes", type=int, required=True)
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--linear-storage", choices=("bf16", "nvfp4"), required=True)
    parser.add_argument("--ops-limit", type=int, default=40)
    parser.add_argument("--elements-limit-mib", type=int, default=40)
    args = parser.parse_args()
    try:
        scenarios = estimate(json.loads(args.config.read_text()), args.weight_bytes, prompt=args.prompt,
                             nvfp4=args.linear_storage == "nvfp4", ops_limit=args.ops_limit,
                             elements_limit_mib=args.elements_limit_mib)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"runtime": "Ollama 0.40.19 / MLX 0.32.5 Metal", "prompt_tokens": args.prompt,
                      "ops_limit": args.ops_limit, "elements_limit_mib": args.elements_limit_mib,
                      "scenarios": scenarios}, indent=2))


if __name__ == "__main__":
    main()
