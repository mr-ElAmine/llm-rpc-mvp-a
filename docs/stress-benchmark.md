# Stress Benchmark

POC A.2 keeps the same architecture and measures behavior under more load.

It does not add a scheduler, a gateway, or a new distributed design. The goal is only to understand local Docker CPU RPC overhead.

## Command

```bash
python -m llm_rpc_mvp models download qwen2.5-0.5b
python -m llm_rpc_mvp models download smollm2-135m

python -m llm_rpc_mvp bench-stress \
  --models qwen2.5-0.5b,smollm2-135m \
  --max-tokens 32,128,256,512 \
  --runs 5 \
  --warmup-runs 1
```

Add four local workers:

```bash
python -m llm_rpc_mvp bench-stress --include-four-workers
```

## Matrix

The default stress matrix covers:

- models: Qwen2.5 0.5B and SmolLM2 135M
- lengths: 32, 128, 256, 512 generated tokens
- modes: baseline, RPC 1 worker, RPC 2 workers
- runs: one warmup run plus five measured warm runs per combination
- generation settings: `temperature=0`, `top_p=1`

## Metrics

Keep these fields from llama.cpp server timings:

- `prompt_n`
- `prompt_ms`
- `prompt_per_second`
- `predicted_n`
- `predicted_ms`
- `predicted_per_second`

The table reports warm-run medians and min/max ranges. Cold runs are stored separately in JSON and shown as a separate reference value.
It also reports requested `max_tokens`, actual `predicted_n`, and marks `early stop` when the model ends far before the requested generation length.

## Results

Results are written to:

```text
benchmarks/results/<timestamp>/
```

Each run has its own JSON file. The final `summary.json` contains every run plus grouped summaries. Warmup runs are separated from measured warm runs.

Every run JSON stores the typed request object used for the API call. Check
`result.request.max_tokens`, `result.request.temperature`, and
`result.request.top_p` if you need to verify the payload parameters.

Docker CPU/RAM samples from `docker stats` are included when available.

## Current Interpretation

At POC A.1, Docker CPU local showed:

```text
RPC 1 worker: roughly equivalent to baseline
RPC 2 workers: slightly slower than baseline on short generations
```

Hypothesis:

```text
RPC overhead + Docker networking + CPU contention on the same host offset any gain.
```

POC A.2 checks whether that changes as `max_tokens` grows and the fixed RPC overhead is amortized.

If a row shows `early stop = yes`, do not use it to compare long-generation throughput. First adjust the prompt or model so `predicted_n` gets close to the requested `max_tokens`.
