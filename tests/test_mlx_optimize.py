import json

import pytest

from luftfit.mlx_configurations import Case
from luftfit.mlx_optimize import Candidate, enumerate_cases, shortlist, verified_frontier


def test_search_respects_workload_kv_compatibility_and_quality(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"max_position_embeddings": 9000}))
    variant = {"config": "config.json", "weight_bytes": 100, "kv_dtype": "bfloat16"}
    manifest = {
        "variants": {"bf16": variant | {"quality": {"float": .99, "4": .91}}, "affine4": variant},
        "requirements": {"min_prompt": 4000, "min_output": 64, "min_quality": .9},
        "search": {"prompt": [2048, 4096], "output": [32, 64], "batch": [1, 2],
                   "kv_bits": [None, 4], "prefill_step": [512, 1024],
                   "clear_cache_after_prefill": [False, True]},
        "defaults": {"quantized_kv_start": 512},
    }
    cases, _, quality, rejected = enumerate_cases(manifest, tmp_path)
    assert len(cases) == 12
    assert {case.variant for case in cases} == {"bf16"}
    assert rejected == {"below_workload_minimum": 96, "single_request_path_requires_batch_one": 8,
                        "no_quality_evidence_at_required_level": 12}
    assert {quality[case.name] for case in cases} == {.99, .91}
    assert all(case.prompt == 4096 and case.output == 64 and (not case.single or case.batch == 1) for case in cases)


def estimate(name, variant, peak, decode, traffic, *, kv=None, clear=False, quality=None):
    case = Case(name, variant, 4096, kv_bits=kv, clear_cache_after_prefill=clear)
    return Candidate(case, 80, peak, "test_estimate", traffic, traffic, quality, decode)


def test_shortlist_uses_both_budgets_and_covers_precision_alternatives():
    items = [estimate("bf16-float", "bf16", 100, 90, 90),
             estimate("bf16-q4", "bf16", 94, 65, 100, kv=4),
             estimate("q4-float", "q4", 90, 65, 101),
             estimate("q4-float-clear", "q4", 90, 54, 101, clear=True)]
    fronts, choices = shortlist(items, 95, 3, 0, decode_budget=60)
    assert "q4-float" not in [item.case.name for item in fronts]
    assert list(choices) == ["q4-float-clear", "bf16-q4", "bf16-float"]


def test_verified_frontier_preserves_unknown_quality_and_excludes_unmeasured_cases():
    items = [estimate("known-slow", "bf16", 100, 90, 100, quality=.93),
             estimate("known-fast", "affine8", 90, 80, 80, quality=.95),
             estimate("unknown-precision", "affine4", 90, 60, 50),
             estimate("unmeasured", "affine2", 50, 30, 25),
             estimate("over-budget", "bf16", 200, 180, 220)]

    def measured(peak, latency, throughput, status="fits_measured_budget"):
        return {"status": status, "process_peak_bytes": peak,
                "median_first_response_seconds": latency, "median_decode_tokens_per_second": throughput}

    readings = {"known-slow": measured(100, .2, 30), "known-fast": measured(90, .1, 40),
                "unknown-precision": measured(80, .08, 45),
                "over-budget": measured(200, .5, 20, "exceeds_measured_budget")}
    assert verified_frontier(items, readings) == ["known-fast", "unknown-precision"]
