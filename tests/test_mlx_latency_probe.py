import json
import sys

import pytest

from luftfit import mlx_latency_probe
from luftfit.mlx_latency_probe import make_plan, probe


CONFIG = {
    "hidden_size": 512, "intermediate_size": 1536, "num_hidden_layers": 4,
    "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 4096,
    "torch_dtype": "bfloat16",
}


def test_probe_reads_weight_format_and_accepts_independent_kv_precision():
    affine = {"mode": "affine", "bits": 4, "group_size": 64}
    dense = make_plan(CONFIG, 512, 2048, kv_bits=4)
    packed = make_plan(CONFIG | {"quantization": affine}, 512, 2048, dtype="float16")

    assert dense["dtype"] == "bfloat16"
    assert dense["weight_quantization"] is None
    assert dense["kv_quantization"] == {"bits": 4, "group_size": 64}
    assert packed["dtype"] == "float16"
    assert packed["weight_quantization"] == affine
    assert packed["kv_quantization"] is None
    assert dense["attention"] == packed["attention"] == {
        "layers": 4, "query_heads": 4, "kv_heads": 2, "head_dim": 128,
    }


def test_probe_rejects_unknown_packing_and_checks_tensor_budget_before_using_metal():
    with pytest.raises(ValueError, match="native MLX quantization metadata"):
        make_plan(CONFIG | {"quantization_config": {"quant_method": "gptq"}}, 512, 2048)
    plan = make_plan(CONFIG, 512, 2048)
    with pytest.raises(ValueError, match="exceed the planned tensor budget"):
        probe(plan, samples=1, budget_bytes=plan["planned_tensor_bytes"] - 1)


def test_cli_batches_shapes_in_order_and_preserves_single_shape_output(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG))
    monkeypatch.setattr(mlx_latency_probe, "probe", lambda plan, samples, budget_bytes: {"plan": plan})

    monkeypatch.setattr(sys, "argv", ["mlx_latency_probe", str(config), "--shape", "512x2048", "--shape", "1x2048"])
    mlx_latency_probe.main()
    batch = json.loads(capsys.readouterr().out)["probes"]
    assert [result["plan"]["query_tokens"] for result in batch] == [512, 1]

    monkeypatch.setattr(sys, "argv", ["mlx_latency_probe", str(config),
                                     "--query-tokens", "512", "--key-tokens", "2048"])
    mlx_latency_probe.main()
    assert json.loads(capsys.readouterr().out) == batch[0]
