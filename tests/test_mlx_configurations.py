from luftfit.mlx_configurations import Case, recommend, summarize_trials


def test_recommendations_compare_only_equivalent_workloads_and_measured_fits():
    cases = [
        Case("small-chunk", "bf16", 8192, prefill_step=512),
        Case("large-chunk", "bf16", 8192, prefill_step=2048),
        Case("unverified", "bf16", 8192),
        Case("less-context", "bf16", 4096),
        Case("quantized-weights", "affine4", 8192),
    ]

    def reading(seconds, peak):
        return {"status": "fits_measured_budget", "median_first_response_seconds": seconds,
                "median_decode_tokens_per_second": 50, "process_peak_bytes": peak}

    small, short, quantized = recommend(cases, {
        "small-chunk": reading(2, 100), "large-chunk": reading(1, 200),
        "unverified": {"status": "unverified"}, "less-context": reading(0.5, 50),
        "quantized-weights": reading(0.7, 75),
    })
    assert small["fastest_first_response"] == "large-chunk"
    assert small["pareto_optimal"] == ["small-chunk", "large-chunk"]
    assert short["fastest_first_response"] == "less-context"
    assert quantized["fastest_first_response"] == "quantized-weights"


def test_budget_gate_uses_worst_run_and_requires_decode_p95_when_requested():
    case = Case("default", "bf16", 4096)

    def trial(peak, p95):
        return {"status": "completed", "process_lifetime_high_water_bytes_at_benchmark_end": peak,
                "phases": {"prefill": {"mlx_allocator_peak_bytes": 50, "seconds": 0.1},
                           "decode": {"process_footprint_p95_bytes": p95, "generated_tokens_per_second": 90}}}

    assert summarize_trials(case, [trial(99, 70), trial(101, 70)], 100, 80)["status"] == "exceeds_measured_budget"
    assert summarize_trials(case, [trial(99, 81)], 100, 80)["status"] == "exceeds_measured_budget"
    assert summarize_trials(case, [trial(99, None)], 100, 80)["status"] == "unverified"
    assert summarize_trials(case, [trial(99, None)], 100, None)["status"] == "fits_measured_budget"
    quantized = Case("q4-kv", "bf16", 4096, kv_bits=4)
    assert summarize_trials(quantized, [trial(99, 70)], 100, 80)["status"] == "unverified"
