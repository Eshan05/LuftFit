We are studying what limits a local inference workload on a given machine. Our question is **"Before downloading a model, can we predict whether it will fit and how much context it can reliably handle?"** We extend the core question into four checks.

- Which settings change whether the workload fits, and by how much? Consider prompt and output length, concurrency, weight quantization, KV cache format, and runtime.
- Which phase sets the limit? Which bytes belong to model weights, the growing KV cache, temporary buffers, or buffers the allocator keeps for reuse?
- When a configuration is close to the limit, can we predict whether it will finish without sustained paging or a slowdown? How often do we make a false fit call?
- If the requested context exceeds the budget, does changing the weight or KV cache quantization recover enough usable prompt space?

In effect, LuftFit should investigate **which configurations fit, under what conditions, and with what evidence**. A fit recommendation should apply to the chosen runtime and workload. Its reliability has to be tested on models held out of calibration.

The research goal is to generalize across model families and sizes, machines, and inference runtimes. Use individual benchmarks to test a specific workload on a specific runtime and machine. Document what would need to be verified before extending a finding to other configurations. Keep model- and runtime-specific assumptions explicit when implementing the estimator.

Keep LuftFit's default estimate lightweight enough to run on the machines it is sizing. Use model metadata and runtime rules without loading weights or requiring an accelerator. Keep runtime probes and full-model profiling opt-in. Measure estimator wall time and peak memory on long-context inputs when adding replay logic.

Three kinds of work support that question.

1. Estimate memory from model metadata. Account for weights, the KV cache, startup copies, and when the runtime allocates, reuses, and releases buffers. Compare against weights plus KV on the same MLX workload.
2. Run repeatable comparisons that isolate the source of a memory increase. Measure startup, prefill, and decode separately. Track allocator memory, whole-process footprint, peak, p95, paging, and generation speed.
3. Freeze predictions before testing held-out models and configurations. Report error, false fit calls, and cases where the evidence is too thin to decide. Check the proposed context limit and quantization change against actual runs.

These features support the core question. They enable a loop of 'Pick a model, runtime, and budget → Estimate peak and sustained memory → Find the usable prompt limit after reserving room for output → Change weight or KV quantization if needed → Recalculate'. Each recommendation should follow from the measured evidence. Flag uncertainty where the evidence leaves the fit decision open.

> [!NOTE]
> The research goal is a novel algorithm for predicting inference memory from model metadata and the runtime's allocation, reuse, and retention of buffers. Use the simple memory formula as a baseline. Establish the contribution through comparison with prior work and tests on held-out models.

***IMP*** If work drifts from this question, flag it to the user with evidence and say what should be done instead.
