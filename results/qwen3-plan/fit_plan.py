"""Derive a symbolic allocation schedule from Qwen3 prefill traces."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from math import prod
from pathlib import Path

from capture.extract import MIN_BLOCK, prefill


AXES = ("queries", "hidden", "ffn", "offset", "keys", "capacity", "growth")


def variables(offset, queries, config):
    keys = offset + queries
    capacity = (keys + 255) // 256 * 256
    return dict(queries=queries, hidden=config["hidden_size"], ffn=config["intermediate_size"],
                offset=offset, keys=keys, capacity=capacity, growth=capacity-offset)


def aligned(size):
    return (size + MIN_BLOCK - 1) // MIN_BLOCK * MIN_BLOCK if size > MIN_BLOCK else size


def infer_sizes(values, shapes):
    for count in range(4):
        rules = []
        for axes in combinations_with_replacement(AXES, count):
            basis = [prod(shape[a] for a in axes) for shape in shapes]
            if basis[0] == 0:
                continue
            coefficient, remainder = divmod(values[0], basis[0])
            if coefficient and not remainder and all(coefficient * a == b for a, b in zip(basis, values)):
                rules.append((coefficient, axes))
        if rules:
            return rules
    raise ValueError(f"Unresolved allocation-size rule: {values}")


def signature(allocations, ops):
    rows = [e.site for e in allocations]
    dispatch = [e[2:3] + e[9:13] for e in ops]
    names = [e[-1].partition(b"\0")[0] for e in ops]
    hashes = [sha256(repr(p).encode()).hexdigest() for p in (rows, dispatch)]
    return hashes + [sha256(repr(names).encode()).hexdigest() if all(names) else None]


def transcript(events, old_bytes):
    alive = {}
    allocations = []
    releases = []
    external = []
    residual = 0
    small_live = 0
    for event in events:
        if event.kind in (1, 3):
            if event.requested > MIN_BLOCK:
                assert event.kind == 1 and event.size == aligned(event.requested)
                alive[event.address] = len(allocations)
                allocations.append(event)
                releases.append(None)
            else:
                alive[event.address] = -1
                small_live += event.size
                residual = max(residual, small_live)
        else:
            assert event.kind in (2, 4)
            index = alive.pop(event.address, None)
            if index is None:
                if event.size > MIN_BLOCK:
                    assert event.size == old_bytes, (event.size, old_bytes)
                    external.append(len(allocations))
            elif index == -1:
                small_live -= event.size
            else:
                releases[index] = len(allocations)
    return allocations, releases, external, residual


def mode(offset, queries):
    if queries % 256:
        raise ValueError(f"Unobserved alignment for an allocation rule: {queries} queries")
    if offset == 0 and queries == 2048:
        return "first"
    if offset and 512 <= queries <= 1024:
        return "short"
    if offset and 1536 <= queries <= 2048:
        return "long"
    raise ValueError(f"Unobserved prefill shape: offset {offset}, queries {queries}")


def kv_stride(config):
    return 2 * config["num_key_value_heads"] * config["head_dim"]


def export_calibration(directory):
    rows = []
    for path in sorted(directory.glob("train-*.json")):
        label = path.stem.split("-")[1]
        metadata = json.loads((directory / f"{label}-metadata.json").read_text())
        config = metadata["config"]
        stride = kv_stride(config)
        for offset, queries, initial, events, ops, peak in prefill(path.with_suffix("")):
            row = {"run": path.stem, "offset": offset, "queries": queries,
                   "active_peak_bytes_through_chunk": peak}
            try:
                kind = mode(offset, queries)
            except ValueError as error:
                rows.append(row | {"excluded": str(error)})
                continue
            allocations, releases, external, residual = transcript(events, stride * offset)
            assert len(external) <= (2 * config["num_hidden_layers"] if offset else 0)
            resident_kv = 2 * config["num_hidden_layers"] * offset * stride
            rows.append(row | {
                "mode": kind, "dimensions": variables(offset, queries, config),
                "entry_auxiliary_bytes": initial - metadata["aligned_weight_bytes"] - resident_kv,
                "requests": [event.requested for event in allocations],
                "releases": releases, "external_releases": external,
                "small_bytes": residual, "signatures": signature(allocations, ops),
            })
    if not rows:
        raise ValueError(f"No training traces in {directory}")
    return rows


def compile_plan(calibration, split_short=False):
    compiled = {}
    overheads = set()
    groups = defaultdict(list)
    for row in calibration:
        if "excluded" not in row:
            kind = row["mode"]
            if split_short and kind == "short":
                kind = f"short-{row['offset']}-{row['queries']}"
            groups[kind].append(row)
            overheads.add(row["entry_auxiliary_bytes"])
    if len(overheads) != 1:
        raise ValueError("Entry allocation overhead differed across traces")
    for kind, group in groups.items():
        shapes = [row["dimensions"] for row in group]
        signatures = [row["signatures"] for row in group]
        if len({sig[0] for sig in signatures}) != 1:
            raise ValueError(f"Allocation sites differ across {kind} chunks")
        requests = [row["requests"] for row in group]
        if len({len(row) for row in requests}) != 1:
            raise ValueError(f"Allocation count differs across {kind} chunks")
        schedules = {
            json.dumps([row["releases"], row["external_releases"]]) for row in group
        }
        compiled[kind] = {
            "requests": [infer_sizes(list(observed), shapes) for observed in zip(*requests)],
            "schedules": [json.loads(row) for row in sorted(schedules)],
            "small_bytes": max(row["small_bytes"] for row in group),
            "allocation_sites_sha256": signatures[0][0],
            "dispatch_sites_sha256": sorted({s[1] for s in signatures}),
            "kernel_sequences_sha256": sorted({s[2] for s in signatures if s[2] is not None}),
            "observations": len(group),
        }
    plan = {"entry_auxiliary_bytes": overheads.pop(), "chunk_modes": compiled}
    if split_short:
        plan["short_shape_keys"] = True
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Normalized calibration JSON or directory of native traces")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-output", type=Path)
    parser.add_argument("--split-short", action="store_true",
                        help="Keep separate short-chunk plans for each observed cache offset and query length")
    args = parser.parse_args()
    if args.input.is_dir():
        calibration = export_calibration(args.input)
    else:
        calibration = json.loads(args.input.read_bytes())
    if args.calibration_output:
        with args.calibration_output.open("x") as output:
            json.dump(calibration, output, separators=(",", ":"))
            output.write("\n")
    plan = compile_plan(calibration, args.split_short)
    with args.output.open("x") as output:
        json.dump(plan, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
