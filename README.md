# llama.cpp RPC Docker MVP

Local CPU-only proof of concept for `llama.cpp` RPC with Docker Compose.

It starts:

- one OpenAI-compatible `llama-server` on `http://localhost:8080`
- two RPC workers on the internal Docker network
- one small GGUF model mounted from `./models`
- one typed Python CLI to control the whole demo

```text
Client
  -> llama-server :8080
    -> rpc-worker-1:50052
    -> rpc-worker-2:50052
```

This is not a performance benchmark. The goal is to prove the local orchestration shape before testing native Metal, real remote GPU workers, routing, fallback, and a production gateway.

## Requirements

- Docker Desktop or Docker Engine with Docker Compose
- Python 3.9+
- Enough Docker memory to compile `llama.cpp`

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick Start

```bash
python -m llm_rpc_mvp setup
python -m llm_rpc_mvp models download qwen-0.5b
python -m llm_rpc_mvp up
python -m llm_rpc_mvp check
python -m llm_rpc_mvp test
python -m llm_rpc_mvp bench
python -m llm_rpc_mvp bench-compare
python -m llm_rpc_mvp bench-stress
```

Stop everything:

```bash
python -m llm_rpc_mvp down
```

## Commands

```bash
python -m llm_rpc_mvp doctor
python -m llm_rpc_mvp models list
python -m llm_rpc_mvp models download qwen-0.5b
python -m llm_rpc_mvp models use smollm2-135m
python -m llm_rpc_mvp up --no-build
python -m llm_rpc_mvp logs llama-server --no-follow
python -m llm_rpc_mvp bench-compare --runs 10 --max-tokens 256
python -m llm_rpc_mvp bench-compare --include-four-workers
python -m llm_rpc_mvp bench-stress --models qwen2.5-0.5b,smollm2-135m --max-tokens 32,128,256,512 --runs 5 --warmup-runs 1
python -m llm_rpc_mvp models inspect qwen2.5-0.5b --shards 4
```

The `Makefile` exposes the same common actions:

```bash
make install
make model
make up
make check
make test
make bench
make compare
make stress
make down
```

## Benchmark Comparison

The most useful next measurement is not raw speed. It is comparing the same
prompt across modes:

```bash
python -m llm_rpc_mvp bench-compare --runs 10 --max-tokens 256
```

The comparison command forces stable generation settings:

```text
temperature=0
top_p=1
same prompt
same max_tokens
```

It writes one JSON file per run plus a `summary.json` in:

```text
benchmark-results/<timestamp>/
```

The final table reports medians and min/max ranges for:

- TTFT
- total time
- `predicted_per_second` from llama.cpp server timings
- `predicted_n` from llama.cpp server timings

Default modes:

| Mode | Meaning |
| --- | --- |
| `baseline` | `llama-server` only, no `--rpc` |
| `RPC 1 worker` | local CPU + `rpc-worker-1` |
| `RPC 2 workers` | local CPU + `rpc-worker-1` + `rpc-worker-2` |

Optional local scaling test:

```bash
python -m llm_rpc_mvp bench-compare --include-four-workers --runs 10 --max-tokens 256
```

The four-worker mode starts `rpc-worker-3` and `rpc-worker-4` through a Docker
Compose profile. It is still a local CPU simulation, not proof of production
scaling.

## Stress Benchmark

POC A.2 explores whether RPC overhead changes with generation length, model size,
and worker count:

```bash
python -m llm_rpc_mvp models download qwen2.5-0.5b
python -m llm_rpc_mvp models download smollm2-135m

python -m llm_rpc_mvp bench-stress \
  --models qwen2.5-0.5b,smollm2-135m \
  --max-tokens 32,128,256,512 \
  --runs 5 \
  --warmup-runs 1
```

This runs one warmup run plus five measured warm runs per combination.

Default modes:

- baseline
- RPC 1 worker
- RPC 2 workers

Optional:

```bash
python -m llm_rpc_mvp bench-stress --include-four-workers
```

Stress results are written to:

```text
benchmarks/results/<timestamp>/
```

Each run includes the typed request object sent to the API, including
`request.max_tokens`, `request.temperature`, and `request.top_p`. It also
stores llama.cpp server timings and Docker CPU/RAM stats when `docker stats`
is available.

The table shows both requested and actual generation length. If `predicted_n`
is far below the requested `max_tokens`, the row is marked as `early stop`.

## Models

Model files are not committed.

Known presets:

- `qwen2.5-0.5b` / `qwen-0.5b`: better demo quality, about 379 MB
- `smollm2-135m`: tiny and fast, about 101 MB

Downloads go to `./models`. The active model is stored in `.env` as `MODEL_PATH`.

Manual fallback:

```text
Put a compatible GGUF file in ./models/model.gguf
Then set MODEL_PATH=/models/model.gguf in .env
```

## Model Inspection

Before interpreting RPC performance, inspect the model structure:

```bash
python -m llm_rpc_mvp models inspect current --shards 4
python -m llm_rpc_mvp models inspect qwen2.5-0.5b --shards 4
```

This reads the GGUF header, counts tensors per layer, estimates bytes per
layer from GGUF offsets, and prints a theoretical contiguous layer sharding
plan.

For the local Qwen2.5 0.5B GGUF, the inspection finds:

```text
architecture: qwen2
layers: 24
tensors: 290
4-shard plan: 0-5, 6-11, 12-17, 18-23
```

See [docs/model-inspection.md](docs/model-inspection.md).

## Configuration

Copy `.env.example` to `.env` or run:

```bash
python -m llm_rpc_mvp setup
```

Important values:

```env
MODEL_PATH=/models/model.gguf
RPC_WORKERS=rpc-worker-1:50052,rpc-worker-2:50052
TENSOR_SPLIT=1,1,1
N_GPU_LAYERS=999
CTX_SIZE=2048
LLAMA_THREADS=4
RPC_THREADS=4
```

`TENSOR_SPLIT=1,1,1` targets the local CPU plus the two RPC devices. If a future `llama.cpp` version rejects it, set `TENSOR_SPLIT=`.

For a true no-RPC baseline, the CLI temporarily starts `llama-server` with:

```env
RPC_WORKERS=
TENSOR_SPLIT=
N_GPU_LAYERS=0
```

## Project Layout

```text
.
├── README.md
├── LICENSE
├── Makefile
├── Dockerfile.llama
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── docs/
│   ├── model-inspection.md
│   ├── performance-analysis.md
│   └── stress-benchmark.md
├── .env.example
├── models/
│   └── .gitkeep
└── llm_rpc_mvp/
    ├── __main__.py
    ├── cli.py
    ├── core.py
    └── types.py
```

## Troubleshooting

Missing model:

```bash
python -m llm_rpc_mvp models download qwen-0.5b
```

Docker build killed by memory pressure:

```env
LLAMA_BUILD_JOBS=1
```

Port `8080` already used:

```bash
lsof -i :8080
```

or change the published port in `docker-compose.yml` and pass:

```bash
python -m llm_rpc_mvp test --base-url http://localhost:8081
```

Workers not visible:

```bash
docker compose ps
python -m llm_rpc_mvp check
python -m llm_rpc_mvp logs llama-server --no-follow
```

## Security

Do not expose RPC port `50052` to the public Internet.

This MVP is local-only. For real multi-machine experiments, use a private LAN, WireGuard, or Tailscale, then add authentication, encryption, health checks, routing, and fallback in front of the workers.

## Roadmap

- Phase A: local Docker CPU simulation
- Phase B: native macOS Metal benchmark
- Phase C: real remote GPU workers
- Phase D: OpenAI-compatible gateway with API keys and logs
- Phase E: scheduler, routing, fallback, worker scoring
- Phase F: small workers for preprocessing and batch tasks

## License

MIT. Downloaded models and `llama.cpp` keep their own licenses.
