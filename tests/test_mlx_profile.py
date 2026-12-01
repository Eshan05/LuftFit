from luftfit.mlx_profile import Sample, summarize


def test_p95_weights_time_and_keeps_short_peak_separate():
    result = summarize([
        Sample(0, 100, 100, 80, 20, 1),
        Sample(0.97, 300, 320, 280, 90, 2),
        Sample(0.99, 320, 320, 290, 95, 2),
        Sample(1, 340, 360, 300, 100, 1),
    ])

    assert result["process_footprint_p95_bytes"] == 100
    assert result["mlx_active_p95_bytes"] == 80
    assert result["process_footprint_sampled_peak_bytes"] == 340
    assert result["process_footprint_phase_high_water_bytes"] == 360
    assert abs(result["host_warning_or_critical_sampled_seconds"] - 0.03) < 1e-9


def test_boundary_only_phase_does_not_inherit_previous_high_water_as_its_peak():
    result = summarize([
        Sample(0, 200, 330, 100, 80, None),
        Sample(0.005, 240, 330, 120, 80, None),
    ])

    assert result["process_footprint_p95_bytes"] is None
    assert result["mlx_active_p95_bytes"] is None
    assert result["process_footprint_phase_high_water_bytes"] is None
    assert result["process_footprint_sampled_peak_bytes"] == 240
    assert result["process_lifetime_high_water_bytes_at_end"] == 330
    assert result["host_warning_or_critical_sampled_seconds"] is None
