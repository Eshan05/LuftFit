# LuftFit

## Reactive / Diagnosis

Start with the SmolLM2 12K miss. The forecast put decode p95 at 621 MiB, while the default MLX run used 1,061 MiB. Clearing reusable buffers after prefill lowered decode p95 to 641 MiB. Both settings had already reached about 1,099 MiB during prefill.

1. The transition replay now tracks live, reusable, and explicitly released KV buffers from the final prompt-chunk clear to decode entry. The SmolLM2 check reproduced the default and clear-after-prefill behavior, including the change when KV growth moved into the last prompt chunk.
2. Compare predicted and measured peak and p95 by phase. Keep allocator memory and whole-process footprint separate. Use paging and decode speed to check whether a memory increase matters to the workload.
3. Freeze the revised predictions and check them against a held-out model. Compare with weights plus KV and the measured MLX baseline. Count false fit calls near the budget and report any cases the replay still cannot explain.

The dense BF16 replay now follows prompt chunks and decode, models two KV release schedules, and can use synthetic attention measurements. In six fresh workloads on one MLX-LM machine, retiring replaced KV at the end of each forward lowered median prefill active-peak error from 52.3% to 22.3%. Isolated attention probes did not resolve the remaining peak. Check which non-KV temporaries remain live across layer and command-buffer boundaries before turning either schedule into a fit recommendation.

## Proactive

Start with a model, runtime, and memory budget. From model metadata and the runtime's allocation rules, estimate the largest prompt that fits after reserving output tokens and allowing for concurrent requests. Check the startup and prefill peaks separately from sustained decode memory.

If the requested context exceeds the budget, identify the limiting cost. Try a smaller weight format when the weights dominate, or a smaller KV cache format when memory grows with context. Recalculate the usable prompt limit for each option. Show where the estimate is uncertain, and check the proposed limit against measured runs before treating it as reliable.

The MLX-LM affine KV estimate now covers packed storage, conversion timing, and the largest dense score tensor after conversion for a single request. Next, measure conversion and prefill peaks and combine them with weight and runtime memory before using quantization to recommend a context limit.

For prefill, check whether full attention materializes scores at each candidate chunk size. The kernel can change with the chunk size. If the score bound leaves fit undetermined, run the selected-chunk probe with synthetic shared weights to capture the layer graph and KV growth. Check that estimate on held-out workloads. If it still misses, trace the difference between MLX active memory, retained buffers, and the process footprint before changing the forecast. Keep fit undetermined near the budget until the evidence supports a call.

## Operational fit

Before downloading weights, forecast the largest context that fits the user's
working RAM budget and meets their latency limits. Flag uncertain cases near
either limit. Start with the memory-budget forecast as the baseline for paging
risk. Use OS counters from validation runs to score frozen forecasts and keep
a paging-risk refinement only if it improves decisions on held-out workloads.

The [saved-trial evaluator](docs/usage.md#check-operational-fit-from-saved-trials) checks peak process memory, first-response time, and decode speed. It requires the requested output to complete and reports the largest passing context on the tested grid for each output length and batch size.

- The [experimental responsiveness forecast](docs/usage.md#forecast-responsiveness-before-downloading-weights) uses synthetic dense MLX-LM layers to estimate first-token time and decode speed. Test frozen ranges on other checkpoint formats, depths and workloads. Track false fits, false exclusions, interval coverage, context-limit error and calibration cost.
- Test physical fit separately under controlled background memory contention. Synchronize system pressure, paging rates and swap occupancy, compression, process footprint, and active and reusable allocator memory with prefill and decode. Check at which point the workload starts to miss its speed target.
- Expand the workload checks to cold and warm starts, repeated requests, and concurrency. Measure request completion and timeouts, streaming stalls and inter-token latency, end-to-end time, queue delay, and the rate of requests that meet their limits.
- Investigate sustained slowdown with host responsiveness, thermal pressure, power, CPU and GPU utilization, bandwidth, and disk activity when these measurements can explain a miss.
- Recheck the [native dense replay](docs/usage.md#search-inference-settings-before-profiling) on larger search grids. If planning is still a bottleneck, measure how much prefill replay can be shared between candidates and compare the resulting forecasts with the Python reference.
