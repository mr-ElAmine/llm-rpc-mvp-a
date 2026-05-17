# Performance Analysis

This MVP measures the local Docker RPC shape. It is not a production performance benchmark.

## Why Multiple Runs

Single short generations are noisy. Different modes can produce different output lengths, so one run is not enough to compare baseline, one RPC worker, and two RPC workers.

Use:

```bash
python -m llm_rpc_mvp bench-compare --runs 10 --max-tokens 256
```

The benchmark keeps the same prompt and forces:

```text
temperature=0
top_p=1
```

## Preferred Metrics

The old approximate `tokens/s` based on character count is only indicative. It is useful for quick feedback, but not enough for comparison.

Prefer llama.cpp server timings:

- `prompt_n`
- `prompt_ms`
- `prompt_per_second`
- `predicted_n`
- `predicted_ms`
- `predicted_per_second`

The comparison table reports medians and min/max ranges, especially for `predicted_per_second`.

## Interpretation

For POC A.1, the goal is not to prove that RPC is faster. The goal is to prove that:

- baseline works
- RPC with one worker works
- RPC with two workers works
- the cost of RPC does not obviously explode on a tiny local CPU model

Do not conclude production scaling from Docker Desktop CPU results.
