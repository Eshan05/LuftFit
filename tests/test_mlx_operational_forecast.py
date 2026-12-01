from pytest import approx

from luftfit.mlx_operational_forecast import decide, forecast_ranges


def test_operational_forecast_inverts_decode_time_bounds():
    readings = {
        2: [{"first_response_seconds": 0.1, "seconds_per_output_token": 0.002}],
        4: [{"first_response_seconds": 0.2, "seconds_per_output_token": 0.004}],
    }
    ranges = forecast_ranges(readings, 8, {
        "first_response_seconds": [0.5, 1.25],
        "seconds_per_output_token": [0.5, 2],
    })

    assert ranges["first_response_seconds"] == approx((0.2, 0.4, 0.5))
    assert ranges["decode_tokens_per_second"] == approx((62.5, 125, 250))
    assert decide(ranges, 0.5, 60) == "forecast_meets_limits"
    assert decide(ranges, 0.3, 60) == "uncertain"
    assert decide(ranges, 0.5, 300) == "forecast_misses_limits"


def test_unstable_depth_slope_cannot_clear_a_workload():
    readings = {
        2: [{"first_response_seconds": 0.2, "seconds_per_output_token": 0.002}],
        4: [{"first_response_seconds": 0.1, "seconds_per_output_token": 0.004}],
    }
    ranges = forecast_ranges(readings, 8, {"seconds_per_output_token": [0.5, 2]})

    assert ranges["first_response_seconds"] is None
    assert decide(ranges, 1, 60) == "uncertain"
    assert decide(ranges, 1, 300) == "forecast_misses_limits"
