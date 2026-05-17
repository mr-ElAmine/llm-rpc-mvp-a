# GGUF Model Inspection

The stress benchmark showed that local Docker RPC does not automatically create
a meaningful speedup on small CPU-only models. Before adding more architecture,
inspect the GGUF file itself.

The CLI can read a local GGUF header with the Python standard library:

```bash
python -m llm_rpc_mvp models inspect current --shards 4
python -m llm_rpc_mvp models inspect qwen2.5-0.5b --shards 4
python -m llm_rpc_mvp models inspect smollm2-135m --shards 4
```

Optional JSON export:

```bash
python -m llm_rpc_mvp models inspect qwen2.5-0.5b \
  --shards 4 \
  --json-output benchmarks/results/qwen2.5-0.5b-gguf-inspection.json
```

## What It Extracts

- GGUF version
- architecture name
- block count metadata
- tensor count
- tensor dimensions and GGML type
- tensor byte size from GGUF offsets
- layer index from tensor names such as `blk.0.*`
- bytes per layer
- non-layer bytes, usually embeddings and output tensors
- a theoretical contiguous layer sharding plan

## Local Sample: Qwen2.5 0.5B

```text
architecture: qwen2
block_count: 24
layers found: 24
tensors: 290
layer bytes: 235.76 MiB
non-layer bytes: 137.95 MiB
```

The 4-shard theoretical plan is:

| Shard | Layers | Layer count | Tensors | Bytes |
| ----: | ------ | ----------: | ------: | ----: |
| 0 | 0-5 | 6 | 72 | 58.94 MiB |
| 1 | 6-11 | 6 | 72 | 61.17 MiB |
| 2 | 12-17 | 6 | 72 | 57.83 MiB |
| 3 | 18-23 | 6 | 72 | 57.83 MiB |

## Local Sample: SmolLM2 135M

```text
architecture: llama
block_count: 30
layers found: 30
tensors: 272
layer bytes: 70.18 MiB
non-layer bytes: 28.69 MiB
```

The 4-shard theoretical plan is:

| Shard | Layers | Layer count | Tensors | Bytes |
| ----: | ------ | ----------: | ------: | ----: |
| 0 | 0-6 | 7 | 63 | 16.56 MiB |
| 1 | 7-13 | 7 | 63 | 16.82 MiB |
| 2 | 14-21 | 8 | 72 | 18.53 MiB |
| 3 | 22-29 | 8 | 72 | 18.27 MiB |

## Important Limit

This command does not change runtime behavior. It only explains the GGUF
structure and creates a theoretical contiguous layer plan.

The current MVP still relies on llama.cpp runtime flags such as `--rpc`,
`--tensor-split`, and `--n-gpu-layers`. A future phase can use this inspection
step to reason about real worker qualification, routing, placement, and
fallback, but POC A remains a local Docker RPC simulation.
