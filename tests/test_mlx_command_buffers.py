from luftfit.mlx_command_buffers import Buffer, Dispatch, replay
from luftfit.ollama_command_buffers import _Forward


def test_queue_hold_ends_when_the_scheduler_must_wait():
    # With zero as the commit threshold, each dispatch commits a buffer.
    buffers = [Buffer(100, 2) for _ in range(13)]
    operations = [Dispatch((), index) for index in range(len(buffers))]
    assert replay(buffers, operations, set(), ops_limit=0, elements_limit_mib=40) == {
        "completed_on_submit_peak_bytes": 200,
        "scheduler_queue_peak_bytes": 11 * 200,
        "command_buffers": 13,
    }


def test_commit_counter_deduplicates_bound_buffers_and_counts_elements():
    weight = Buffer(1 << 20, 4, resident=True)
    buffers = [weight, Buffer(4, 2), Buffer(4, 2), Buffer(1 << 20, 1), Buffer(4, 2)]
    ops = [Dispatch((0,), 1), Dispatch((0,), 2), Dispatch((0,), 3), Dispatch((), 4)]
    result = replay(buffers, ops, set(), ops_limit=40, elements_limit_mib=1)
    assert result["command_buffers"] == 2
    assert result["completed_on_submit_peak_bytes"] == (1 << 20) + 16


def test_donated_write_preserves_allocation_and_last_reader_owns_lifetime():
    buffers = [Buffer(80, 2), Buffer(100, 2), Buffer(150, 2), Buffer(60, 2)]
    ops = [Dispatch((0,), 1), Dispatch((), 2), Dispatch((1,), 1, allocates=False), Dispatch((1,), 3)]
    result = replay(buffers, ops, {3}, ops_limit=0, elements_limit_mib=40)
    assert result["completed_on_submit_peak_bytes"] == 500
    assert result["scheduler_queue_peak_bytes"] == 780


def test_mixed_projection_bindings_use_storage_elements_for_each_format():
    forward = _Forward(16, True, {"k_proj": "mxfp8"})
    activation = forward.buffer(16 * 512)
    forward.linear(activation, 512, 256, "q_proj")
    forward.linear(activation, 512, 256, "k_proj")
    q, k = forward.dispatches
    assert [forward.buffers[i] for i in q.reads[1:]] == [
        Buffer(16384, 4, True), Buffer(8192, 1, True),
    ]
    assert [forward.buffers[i] for i in k.reads[1:]] == [
        Buffer(32768, 4, True), Buffer(4096, 1, True),
    ]


def test_single_consumer_chain_keeps_one_backing_buffer_and_one_binding():
    buffer = Buffer(1 << 20, 2)
    dispatches = [Dispatch((), 0), Dispatch((0,), 1, donation_candidates=(0,)),
                  Dispatch((1,), 2, donation_candidates=(1,)),
                  Dispatch((2,), 3, donation_candidates=(2,))]
    assert replay([buffer] * 4, dispatches, {3}, ops_limit=40, elements_limit_mib=1) == {
        "completed_on_submit_peak_bytes": 2 << 20,
        "scheduler_queue_peak_bytes": 2 << 20,
        "command_buffers": 1,
    }


def test_other_reader_and_retained_state_prevent_donation():
    buffer = Buffer(100, 2)
    with_other_reader = [Dispatch((), 0), Dispatch((0,), 1, donation_candidates=(0,)), Dispatch((0,), 2)]
    retained_input = [Dispatch((), 0), Dispatch((0,), 1, donation_candidates=(0,))]
    assert replay([buffer] * 3, with_other_reader, set(), ops_limit=40,
                  elements_limit_mib=40)["scheduler_queue_peak_bytes"] == 600
    assert replay([buffer] * 2, retained_input, {0}, ops_limit=40,
                  elements_limit_mib=40)["scheduler_queue_peak_bytes"] == 400


def test_llama_rotary_path_skips_qk_norm_and_preserves_strided_input():
    forward = _Forward(16, False, {})
    projection = forward.buffer(16 * 4 * 64)
    output = forward.rotary(projection, 4, 64, "llama")
    assert forward.dispatches == [Dispatch((projection,), output)]
