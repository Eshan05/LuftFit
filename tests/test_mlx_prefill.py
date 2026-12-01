from luftfit import mlx_prefill
from luftfit.mlx_prefill import estimate, score_shapes


def test_largest_score_can_be_the_last_full_chunk_or_the_tail():
    assert list(score_shapes(18, 8)) == [(8, 16), (8, 8), (2, 18)]
    assert list(score_shapes(23, 8)) == [(7, 23), (8, 16), (8, 8)]
    assert list(score_shapes(7, 8)) == [(7, 7)]
    assert list(score_shapes(16, 8)) == [(8, 16), (8, 8)]


def test_unknown_fused_and_materialized_paths_make_different_budget_calls():
    kwargs = dict(query_heads=16, prefill_tokens=131072, prefill_step=512,
                  score_dtype="bfloat16", live_weight_bytes=6 * 2**30,
                  allocator_budget_bytes=7 * 2**30)
    unknown = estimate(**kwargs)
    fused = estimate(**kwargs, attention="fused")
    materialized = estimate(**kwargs, attention="materialized")

    assert unknown["one_score_bytes_if_materialized"] == 2 * 2**30
    assert unknown["modeled_score_bytes"] is None
    assert unknown["fit"] == fused["fit"] == "undetermined"
    assert fused["modeled_score_bytes"] == 0
    assert materialized["mlx_active_peak_lower_bound_bytes"] == 8 * 2**30
    assert materialized["fit"] == "exceeds_budget"


def test_missing_step_or_dtype_keeps_the_score_allocation_unknown():
    for metadata in ({"prefill_step": 512}, {"score_dtype": "bfloat16"}):
        result = estimate(16, 4096, attention="materialized", **metadata)
        assert result["modeled_score_bytes"] is None
        assert result["fit"] == "undetermined"


def test_a_lower_bound_equal_to_the_budget_cannot_certify_fit():
    result = estimate(16, 4096, live_weight_bytes=1024, allocator_budget_bytes=1024)
    assert result["fit"] == "undetermined"


def test_total_memory_changes_the_capacity_check_without_changing_the_bound():
    kwargs = dict(query_heads=16, prefill_tokens=4096, live_weight_bytes=3 << 30)
    small = estimate(**kwargs, total_memory_bytes=2 << 30)
    large = estimate(**kwargs, total_memory_bytes=8 << 30)

    assert small["mlx_active_peak_lower_bound_bytes"] == large["mlx_active_peak_lower_bound_bytes"] == 3 << 30
    assert small["fit"] == "exceeds_budget"
    assert large["fit"] == "undetermined"


def test_fused_largest_chunk_does_not_hide_a_smaller_materialized_score(monkeypatch):
    def inspect(shape, kv_heads, head_dim, dtype):
        return {"path": "fused" if shape[-1] == 23 else "materialized"}

    monkeypatch.setattr(mlx_prefill, "local_attention_graph", inspect)
    report = estimate(16, 23, prefill_step=8, score_dtype="bfloat16")
    result = mlx_prefill.inspect_chunk_graphs(report, kv_heads=1, head_dim=512)

    assert result["largest_full_attention_score_shape"] == [1, 16, 7, 23]
    assert result["modeled_full_attention_score_shape"] == [1, 16, 8, 16]
    assert result["modeled_score_bytes"] == 4096
    assert result["local_attention_graph"]["chunks_checked"] == 2
