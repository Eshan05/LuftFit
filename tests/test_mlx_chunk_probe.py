from luftfit.experiment import MIB, render_probe_results
from luftfit.mlx_chunk_probe import selected_chunks


def test_selected_chunks_keep_first_last_two_full_and_partial():
    assert selected_chunks(9729, 1024) == [(0, 1024), (7168, 1024), (8192, 1024), (9216, 512)]
    assert selected_chunks(129, 512) == [(0, 128)]
    assert selected_chunks(1025, 512) == [(0, 512), (512, 512)]


def test_probe_report_counts_hypothetical_false_exclusions():
    case = {
        "batch": 1, "prompt": 4097, "prefill_step": 512,
        "prediction": {"resident_bytes": 100 * MIB, "simultaneous_peak": {"bytes": 90 * MIB}},
        "selected_chunk_probe": {"estimated_peak_bytes": 300 * MIB},
    }
    report = "\n".join(render_probe_results([(case, 250 * MIB)],
                                           [value * MIB for value in (50, 100, 225, 250, 299, 300)]))

    assert "**60.0%** for the baseline and **20.0%** for the probe estimate" in report
    assert "**2** additional correct exclusions and **2** false exclusions" in report
    assert "does not issue a fit verdict" in report
