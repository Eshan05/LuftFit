import pytest

from luftfit.ollama_peak import estimate


CONFIG = {
    "model_type": "lfm3", "layer_types": ["full_attention", "sliding_attention", "conv"],
    "num_hidden_layers": 3, "hidden_size": 128, "intermediate_size": 256,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
    "sliding_window": 256, "conv_L_cache": 7, "max_position_embeddings": 8192,
}
WEIGHTS = 1 << 20
KV_ROW = 4 * 2 * 32


def test_hybrid_cache_storage_uses_per_layer_rules():
    result = estimate({"text_config": CONFIG, "quantization_config": {"quant_algo": "W4A16_NVFP4"}},
                      WEIGHTS, prompt=4097)
    full = 4096 * KV_ROW
    sliding = (255 + 2048) * KV_ROW
    conv = 6 * 128 * 2 + 4
    assert result["weights_plus_cache_peak_bytes"] == WEIGHTS + full + sliding + conv
    assert result["layers_by_cache"] == {"full_attention": 1, "sliding_attention": 1, "conv": 1}


def test_chunk_release_includes_replaced_cache_and_reconciles_peak_bytes():
    result = estimate(CONFIG, WEIGHTS, prompt=4097)
    early, late = (result["scenarios"][key] for key in ("per_layer_release", "per_chunk_release"))
    assert late["active_peak_bytes"] > early["active_peak_bytes"] > result["weights_plus_cache_peak_bytes"]
    assert late["chunk_end_tokens"] == 4096 and late["replaced_cache_bytes"] >= 2048 * KV_ROW
    for scenario in (early, late):
        assert scenario["active_peak_bytes"] == WEIGHTS + sum(scenario[field] for field in (
            "cache_bytes", "replaced_cache_bytes", "temporary_tensor_bytes",
        ))


def test_one_token_prefill_reserves_the_seed_and_pads_attention_caches():
    result = estimate(CONFIG, WEIGHTS, prompt=2)
    assert result["weights_plus_cache_peak_bytes"] == WEIGHTS + 2 * 256 * KV_ROW + 6 * 128 * 2 + 4
    with pytest.raises(ValueError, match="native LFM3"):
        estimate(CONFIG | {"model_type": "gemma4_text"}, WEIGHTS, prompt=2)


def test_qwen3_uses_the_same_replay_with_only_full_attention():
    config = {key: value for key, value in CONFIG.items()
              if key not in ("layer_types", "sliding_window", "conv_L_cache")}
    config["model_type"] = "qwen3"
    result = estimate(config, WEIGHTS, prompt=4097)
    assert result["layers_by_cache"] == {"full_attention": 3}
    assert result["weights_plus_cache_peak_bytes"] == WEIGHTS + 3 * 4096 * KV_ROW
    peak = result["scenarios"]["per_chunk_release"]
    assert peak["layer"] == 1 and peak["stage"] == "block"
    assert peak["replaced_cache_bytes"] == 2 * 2048 * KV_ROW


def test_llama_derives_head_width_and_defaults_to_full_attention():
    config = {key: value for key, value in CONFIG.items()
              if key not in ("layer_types", "head_dim", "sliding_window", "conv_L_cache")}
    config["model_type"] = "llama"
    result = estimate(config, WEIGHTS, prompt=4097)
    assert result["layers_by_cache"] == {"full_attention": 3}
    assert result["weights_plus_cache_peak_bytes"] == WEIGHTS + 3 * 4096 * KV_ROW
