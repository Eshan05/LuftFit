"""Reconcile MLX traces and identify cold-prefill chunk boundaries."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from struct import Struct


ALLOCATOR = Struct("<10Q")
DISPATCH = Struct("<13Q128s")
HEADER = Struct("<II")
BUFFER_HEADER = Struct("<8sQQ")
MIN_BLOCK = 16384


@dataclass(frozen=True)
class Event:
    time: int
    kind: int
    address: int
    size: int
    requested: int
    active: int
    peak: int
    site: tuple[int, ...]


def wall_ns(value):
    return round(datetime.fromisoformat(value).timestamp() * 1000) * 1_000_000


def load_events(prefix):
    def raw_events(path):
        data = path.read_bytes()
        if data.startswith(b"LFALOC01"):
            _, used, overflow = BUFFER_HEADER.unpack_from(data)
            end = BUFFER_HEADER.size + used * ALLOCATOR.size
            if overflow or not 0 < used <= 32768 or end > len(data):
                raise ValueError(f"Incomplete allocator trace: {path.name}")
            return data[BUFFER_HEADER.size:end]
        return data

    data, path = max(((raw_events(path), path) for path in prefix.parent.glob(prefix.name + ".*.allocator")),
                     key=lambda capture: len(capture[0]))
    return [Event(*row[:7], row[7:]) for row in ALLOCATOR.iter_unpack(data)], path


def reconcile(events):
    first, *rest = events
    assert first.kind == 0 and first.active == 0
    active = 0
    generations = {}
    for event in rest:
        if event.kind in (1, 3):
            assert event.address not in generations
            generations[event.address] = event
            active += event.size
        elif event.kind != 5:
            assert event.kind in (2, 4)
            assert generations.pop(event.address).size == event.size
            active -= event.size
        assert active == event.active, (active, event.active)


def load_dispatches(allocator_path):
    data = allocator_path.with_suffix(".dispatch").read_bytes()
    version, used = HEADER.unpack_from(data)
    assert version == 1 and 0 < used < 32768
    return [DISPATCH.unpack_from(data, HEADER.size + index * DISPATCH.size)
            for index in range(used)]


def prefill(prefix, *, require_dispatch=True, use_boundary=False):
    events, allocator_path = load_events(prefix)
    reconcile(events)
    dispatches = load_dispatches(allocator_path) if require_dispatch else []
    log = prefix.with_suffix(".log").read_text().splitlines()
    miss, = [line for line in log if 'msg="cache miss"' in line]
    begin = wall_ns(miss.split()[0].removeprefix("time="))
    phases = json.loads(prefix.with_suffix(".json").read_text())["prefill"]
    previous = 0
    seen_peak = 0
    native_peak = 0
    chunks = []
    for phase in phases:
        end = wall_ns(phase["timestamp"]) + 999999
        queries = phase["processed"] - previous
        ids = next(e for e in events if begin <= e.time <= end and e.kind == 1
                   and e.requested == queries * 4 and not any(e.site))
        if use_boundary:
            # The marker must follow the start of this chunk and coincide with
            # the prefill log or its immediate successor millisecond.
            marker = next(e for e in events if e.kind == 5 and ids.time <= e.time)
            assert end - 999999 <= marker.time <= end + 1000000, (prefix.name, queries, marker.time, end)
            end = marker.time
        chunk = [e for e in events if ids.time <= e.time <= end and e.kind != 5]
        ops = [e for e in dispatches if ids.time <= e[0] <= end]
        seen_peak = max(seen_peak, max(e.active for e in chunk))
        observed = phase["peak"]["value"] * {"MiB": 1 << 20, "GiB": 1 << 30}[phase["peak"]["unit"]]
        assert abs(observed - seen_peak) <= 0.005001 * (1 << 20), (prefix, previous, observed, seen_peak)
        native_peak = max(native_peak, max(e.peak for e in chunk))
        assert native_peak == seen_peak, (prefix, previous, native_peak, seen_peak)
        initial = ids.active - ids.size
        chunks.append((previous, queries, initial, chunk, ops, seen_peak))
        begin = end - 999999
        previous = phase["processed"]
    return chunks


if __name__ == "__main__":
    for path in sorted(Path.cwd().glob("train-*.json")):
        prefix = path.with_suffix("")
        for offset, queries, initial, alloc, ops, peak in prefill(prefix):
            large = [e for e in alloc if e.kind == 1 and e.requested > MIN_BLOCK]
            sig = Counter(e.site[0] for e in large)
            print(prefix.name, offset, queries, round(initial / 2**20, 3), len(large), len(ops),
                  len(sig), round(peak / 2**20, 3), flush=True)
