from luftfit import mlx_budget


def test_recommend_reports_phases_and_backs_off_from_process_peak(monkeypatch):
    calls = []
    verification_peaks = iter([990, 1050, 700, 710])

    def measure(seq, batch, dtype, *, load_only=False):
        calls.append((seq, batch, dtype, load_only))
        if load_only:
            return {"process_peak_mib": 200, "startup_mlx_peak_mib": 120}
        if seq == 192:
            return {"process_peak_mib": next(verification_peaks), "prefill_mlx_peak_mib": 500}
        _, tokens, scores = mlx_budget.features(seq, batch)
        peak = mlx_budget.resident_mib(seq, batch, dtype) + 100 + 320 * tokens + 24 * scores
        return {"process_peak_mib": peak}

    monkeypatch.setattr(mlx_budget, "measure_memory", measure)
    result = mlx_budget.recommend(192, "bfloat16")

    assert calls[0] == (192, 1, "bfloat16", True)
    assert calls[1:6] == [(seq, batch, "bfloat16", False) for seq, batch in mlx_budget.CALIBRATION]
    assert calls[6:] == [(192, 10, "bfloat16", False)] * 2 + [(192, 5, "bfloat16", False)] * 2
    assert result["estimated_batch"] == 10
    assert result["recommended_batch"] == 5
    assert result["startup"] == {"process_peak_mib": 200, "startup_mlx_peak_mib": 120}
    assert result["verification"] == [
        {"batch": 10, "peaks_mib": [990, 1050], "prefill_mlx_peaks_mib": [500, 500]},
        {"batch": 5, "peaks_mib": [700, 710], "prefill_mlx_peaks_mib": [500, 500]},
    ]
