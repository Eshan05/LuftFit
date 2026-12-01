import pytest

from luftfit.mlx_kv import estimate


CONFIG = {
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "full_attention"] * 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
}


def test_quantization_counts_affine_overhead_and_delayed_conversion():
    result = estimate(CONFIG, prompt=1025, output=128, prefill_step=512, quantized_kv_start=513)
    assert result["unquantized_bytes_per_token"] == 2048
    assert result["quantized_bytes_per_token"] == 576
    assert result["conversion"] == {
        "after_tokens": 1024, "phase": "prefill",
        "plain_cache_bytes": 1024 * 2048, "quantized_cache_bytes": 1024 * 576,
    }
    assert result["prefill"]["peak_cache_storage_bytes"] == 1024 * 2048
    assert result["prefill"]["full_attention_kv_bytes"] == 1280 * 576
    assert result["prefill"]["largest_quantized_score"] == {
        "query_tokens": 1, "key_tokens": 1025, "bytes": 4 * 1025 * 2,
    }


def test_unaligned_cache_can_keep_padding_when_growth_starts_at_aligned_offset():
    result = estimate(CONFIG, prompt=961, prefill_step=192, quantized_kv_start=0)
    assert result["prefill"]["cache_tokens_reserved"] == 1088
    assert result["prefill"]["largest_quantized_score"] == {
        "query_tokens": 192, "key_tokens": 960, "bytes": 4 * 192 * 960 * 2,
    }


def test_decode_can_cross_threshold_and_short_request_stays_unquantized():
    short = estimate(CONFIG, prompt=255, output=1, quantized_kv_start=257)
    assert short["conversion"] is None
    assert short["decode"]["full_attention_kv_bytes"] == 256 * 2048

    crossing = estimate(CONFIG, prompt=255, output=3, quantized_kv_start=257)
    assert crossing["conversion"]["phase"] == "decode"
    assert crossing["conversion"]["after_tokens"] == 257
    assert crossing["prefill"]["largest_quantized_score"] is None
    assert crossing["decode"]["full_attention_kv_bytes"] == 512 * 576


def test_unsupported_cache_layout_and_group_alignment_are_rejected():
    mixed = CONFIG | {"layer_types": ["sliding_attention", "full_attention"] * 2}
    with pytest.raises(ValueError, match="layer"):
        estimate(mixed, prompt=128)
    with pytest.raises(ValueError, match="group size"):
        estimate(CONFIG | {"head_dim": 80}, prompt=128)
