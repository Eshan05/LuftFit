"""Replay buffer lifetimes for a single MLX 0.32.5 Metal evaluation stream."""

from collections import Counter
from dataclasses import dataclass


# MLX starts waiting after the eleventh counted submission. An actual GPU can
# complete work sooner. Source: mlx/scheduler.cpp and backend/metal/eval.cpp.
MAX_ACTIVE_TASKS = 10


@dataclass(frozen=True)
class Buffer:
    elements: int
    itemsize: int
    resident: bool = False


@dataclass(frozen=True)
class Dispatch:
    reads: tuple[int, ...]
    write: int
    allocates: bool = True
    donation_candidates: tuple[int, ...] = ()


def replay(buffers: list[Buffer], dispatches: list[Dispatch], retained: set[int], *,
           ops_limit: int, elements_limit_mib: int) -> dict:
    """Track tensor payloads until their final command buffer may complete.

    Resident buffers participate in the commit counter. Their bytes are
    already included in the caller's persistent allocation budget.
    Other buffers with no producer are live from entry, such as prior KV.
    """
    if min(ops_limit, elements_limit_mib) < 0:
        raise ValueError("Commit thresholds must be nonnegative")
    size = len(dispatches)
    chunk_ends = []
    created = [0] * len(buffers)
    last_bound = [-1] * len(buffers)
    backing = list(range(len(buffers)))
    readers = Counter(value for dispatch in dispatches for value in dispatch.reads)
    produced = set()
    seen = set()
    ops = elements = 0

    for index, dispatch in enumerate(dispatches):
        if dispatch.allocates:
            output = dispatch.write
            # A single consumer models unique ownership of a newly produced
            # temporary. Earlier readers can hold storage until GPU completion.
            for donor in dispatch.donation_candidates:
                if (donor in produced and readers[donor] == 1 and donor not in retained
                        and not buffers[donor].resident and buffers[donor] == buffers[output]):
                    backing[output] = backing[donor]
                    break
            else:
                created[output] = index
            produced.add(output)
        for value in (*dispatch.reads, dispatch.write):
            physical = backing[value]
            if physical not in seen:
                elements += buffers[value].elements
                seen.add(physical)
            last_bound[physical] = len(chunk_ends)
        ops += 1
        # CommandEncoder counts distinct bound backing buffers, in elements.
        if ops > ops_limit or (elements >> 20) > elements_limit_mib:
            chunk_ends.append(index)
            ops = elements = 0
            seen.clear()
    if seen:
        chunk_ends.append(size - 1)
    retained_storage = {backing[value] for value in retained}

    def peak(lag):
        deltas = [0] * (size + 1)
        for index, allocation in enumerate(buffers):
            if allocation.resident:
                continue
            last = last_bound[index]
            if index in retained_storage:
                free = size
            elif last < 0:
                continue
            else:
                free = chunk_ends[min(last + lag, len(chunk_ends) - 1)] + 1
            bytes_used = allocation.elements * allocation.itemsize
            deltas[created[index]] += bytes_used
            deltas[free] -= bytes_used
        high = live = 0
        for delta in deltas:
            live += delta
            high = max(high, live)
        return high

    return {"completed_on_submit_peak_bytes": peak(0),
            "scheduler_queue_peak_bytes": peak(MAX_ACTIVE_TASKS),
            "command_buffers": len(chunk_ends)}
