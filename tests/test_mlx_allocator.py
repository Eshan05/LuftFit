from luftfit.mlx_allocator import MetalBufferPool, replay


def test_metal_pool_reuses_closest_match_and_clear_keeps_live_allocations():
    pool = MetalBufferPool(16)
    held = pool.allocate(39)
    match = pool.allocate(47)
    too_large = pool.allocate(79)
    pool.recycle(match)
    pool.recycle(too_large)

    assert pool.allocate(20) == 48
    assert pool.allocate(44) == 48  # 80 is at the exclusive upper reuse limit.
    assert pool.reusable_bytes == 80
    pool.clear()
    assert pool.released_bytes == 80
    assert pool.reusable_bytes == 0
    assert pool.live_bytes == held + 2 * 48


def test_transition_growth_and_clear_only_change_the_reusable_storage():
    config = {
        "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 64,
    }
    aligned = replay(config, prompt=1024)
    unaligned = replay(config, prompt=1026)
    assert aligned["capacity_rows"] == {
        "after_prompt_chunks": 1024, "after_prime": 1024, "after_lookahead": 1280,
    }
    assert unaligned["capacity_rows"] == dict.fromkeys(aligned["capacity_rows"], 1280)
    for schedule, states in aligned["schedules"].items():
        default = states["decode_entry_default"]
        clear = states["decode_entry_clear"]
        assert default["live_kv_bytes"] == clear["live_kv_bytes"] == 4 * 1280 * 256
        assert clear["reusable_kv_bytes"] == 0
        assert clear["released_kv_bytes"] == default["reusable_kv_bytes"]
        assert default["reusable_kv_bytes"] > unaligned["schedules"][schedule]["decode_entry_default"]["reusable_kv_bytes"]
