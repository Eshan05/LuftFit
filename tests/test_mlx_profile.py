from unittest.mock import Mock

from luftfit import mlx_profile
from luftfit.macos_memory import HostPaging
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


def test_phase_vm_rates_use_counter_snapshots_and_their_own_interval(monkeypatch):
    mx = Mock()
    mx.get_active_memory.return_value = 150
    mx.get_cache_memory.return_value = 50
    mx.get_peak_memory.return_value = 200
    memory = Mock()
    memory.process.return_value = (400, 450)
    memory.pressure.return_value = 1
    memory.paging.side_effect = [HostPaging(900, 100, 70, 12, 600, 500),
                                 HostPaging(920, 100, 76, 12, 618, 512)]
    monkeypatch.setattr(mlx_profile, "monotonic", Mock(side_effect=[10, 10.25, 11.75, 12]))

    result = {}
    with mlx_profile.sample_phase(mx, memory, 60, result, keep_samples=False):
        pass

    assert memory.paging.call_count == 2
    assert result["seconds"] == 1.5
    assert result["host_paging_interval_seconds"] == 2
    assert result["host_paging_delta_pages"] == {
        "pageins": 20, "pageouts": 0, "swapins": 6, "swapouts": 0,
        "compressions": 18, "decompressions": 12,
    }
    assert result["host_paging_average_pages_per_second"] == {
        "swapins": 3, "swapouts": 0, "compressions": 9, "decompressions": 6,
    }
