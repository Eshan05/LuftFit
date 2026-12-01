import pytest

from luftfit import mlx_peak
from luftfit.mlx_peak import estimate, schedule
from luftfit.mlx_peak_probe import load_probes, signature


CONFIG = {
    "model_type": "llama", "num_hidden_layers": 2, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 64, "hidden_size": 256,
    "intermediate_size": 768, "vocab_size": 1024,
}


def test_schedule_includes_first_lookahead_in_prefill_and_clears_at_decode_entry():
    rows = list(schedule(prompt=512, output=3, step=256, clear_after_prefill=True))
    assert [(row.phase, row.offset, row.queries, row.capacity) for row in rows] == [
        ("prefill", 0, 256, 256), ("prefill", 256, 255, 512),
        ("prefill", 511, 1, 512), ("prefill", 512, 1, 768),
        ("decode", 513, 1, 768), ("decode", 514, 1, 768),
    ]
    assert [row.offset for row in rows if row.split] == [511]
    assert [row.offset for row in rows if row.clear_before] == [256, 511, 513]


def test_probe_workspace_is_counted_only_for_its_forward_shape():
    settings = {"prompt": 2048, "output": 4, "attention": "fused"}
    baseline = estimate(CONFIG, 1 << 20, **settings)["scenarios"]["per_layer_release"]
    probed = estimate(CONFIG, 1 << 20, attention_probes={(512, 1536): 128 << 20},
                      **settings)["scenarios"]["per_layer_release"]
    assert probed["prefill"]["active_peak_bytes"] >= 128 << 20
    assert probed["prefill"]["active_peak_bytes"] > baseline["prefill"]["active_peak_bytes"]
    assert probed["decode"]["active_peak_bytes"] == baseline["decode"]["active_peak_bytes"]
    assert probed["decode"]["managed_peak_bytes"] == baseline["decode"]["managed_peak_bytes"]


def test_probe_geometry_and_config_must_match():
    data = {
        "mlx": "0.32.5", "signature": signature(CONFIG, batch=1),
        "probes": [{"queries": 256, "keys": 1024, "scratch_bytes": 4096}],
    }
    assert load_probes(data, CONFIG | {"num_hidden_layers": 4}, 1) == {(256, 1024): 4096}
    with pytest.raises(ValueError, match="geometry"):
        load_probes(data, CONFIG, 2)
    with pytest.raises(ValueError, match="unquantized"):
        estimate(CONFIG | {"quantization": {"bits": 4}}, 1024, prompt=512, output=4)


@pytest.mark.parametrize(("layers", "settings"), [
    (1, {"prompt": 1, "output": 1}),
    (1, {"prompt": 17, "output": 2, "prefill_step": 8, "attention": "materialized", "page_size": 1000}),
    (4, {"prompt": 512, "output": 520, "prefill_step": 256, "clear_after_prefill": True}),
    (2, {"prompt": 1026, "output": 3, "batch": 2, "attention": "fused",
         "attention_probes": {(512, 1024): 128 << 20}}),
])
def test_native_replay_matches_python(monkeypatch, layers, settings):
    native = pytest.importorskip("luftfit._mlx_replay").replay
    config = CONFIG | {"num_hidden_layers": layers}

    def require_native(*args):
        result = native(*args)
        assert result is not NotImplemented
        return result

    monkeypatch.setattr(mlx_peak, "_native_replay", require_native)
    observed = estimate(config, 1 << 20, **settings)
    monkeypatch.setattr(mlx_peak, "_native_replay", None)
    assert observed == estimate(config, 1 << 20, **settings)


@pytest.mark.parametrize("scratch", [1 << 60, 1 << 70])
def test_native_replay_falls_back_for_large_integers(monkeypatch, scratch):
    pytest.importorskip("luftfit._mlx_replay")
    settings = {"prompt": 513, "output": 2, "attention_probes": {(512, 512): scratch}}
    observed = estimate(CONFIG, 1 << 20, **settings)
    monkeypatch.setattr(mlx_peak, "_native_replay", None)
    assert observed == estimate(CONFIG, 1 << 20, **settings)
