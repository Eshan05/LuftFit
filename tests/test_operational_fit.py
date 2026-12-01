import pytest

from luftfit.operational_fit import evaluate


def trial(prompt=1024, output=128, batch=1, peak=100, first_response=0.2, decode=30):
    return {
        "status": "completed", "prompt_tokens_per_request": prompt,
        "requested_output_tokens_per_request": output, "batch": batch, "generated_tokens": batch * output,
        "process_lifetime_high_water_bytes_at_benchmark_end": peak,
        "phases": {"prefill": {"seconds": first_response},
                   "decode": {"generated_tokens_per_second": decode} if decode is not None else {}},
    }


def test_all_trials_must_meet_each_limit():
    report = {"measurements": {
        "memory": {"trials": [trial(), trial(peak=101)]},
        "first-response": {"trials": [trial(), trial(first_response=0.21)]},
        "decode": {"trials": [trial(), trial(decode=29)]},
        "passes-at-limit": {"trials": [trial()]},
    }}
    result = evaluate(report, 100, 0.2, 30)
    expected = {"memory": "peak_process_bytes", "first-response": "first_response_seconds",
                "decode": "decode_tokens_per_second"}
    for name, metric in expected.items():
        assert result["cases"][name]["status"] == "fail"
        assert result["cases"][name]["violations"] == [metric]
    assert result["cases"]["passes-at-limit"]["status"] == "pass"


def test_longest_passing_context_uses_complement_and_keeps_workloads_separate():
    report = {"measurements": {
        "short": {"trials": [trial()]},
        "fails": {"trials": [trial(prompt=4096, first_response=0.3)]},
        "different-output": {"trials": [trial(prompt=4096, output=64)]},
        "different-batch": {"trials": [trial(prompt=4096, batch=2)]},
    }, "complement": {"long": {"trials": [trial(prompt=2048)]}}}
    result = evaluate(report, 100, 0.2, 30)
    assert [(row["batch"], row["output_tokens"], row["context_tokens"], row["cases"])
            for row in result["longest_passing_contexts"]] == [
        (1, 64, 4160, ["different-output"]), (1, 128, 2176, ["long"]),
        (2, 128, 4224, ["different-batch"]),
    ]


def test_incomplete_and_unverified_runs_cannot_extend_a_passing_context():
    report = {"measurements": {
        "timed-out": {"trials": [trial(), {"status": "failed"}]},
        "short-output": {"trials": [trial() | {"generated_tokens": 64}]},
        "missing-decode": {"trials": [trial(output=1, decode=None)]},
        "unreached-kv-conversion": {"trials": [trial() | {"kv_bits": 4, "quantized_kv_layers": 0}]},
        "empty": {"trials": []},
    }}
    result = evaluate(report, 100, 0.2, 30)
    for name in ("timed-out", "short-output"):
        assert result["cases"][name]["status"] == "fail"
        assert result["cases"][name]["violations"] == ["completion"]
    for name in ("missing-decode", "unreached-kv-conversion", "empty"):
        assert result["cases"][name]["status"] == "unverified"
    assert result["longest_passing_contexts"] == []

    report["measurements"]["mixed"] = {"trials": [trial(), trial(prompt=2048)]}
    with pytest.raises(ValueError, match="different prompt lengths"):
        evaluate(report, 100, 0.2, 30)
