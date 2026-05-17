.DEFAULT_GOAL := help

.PHONY: help install setup model model-qwen build up down restart logs ps check test bench compare stress clean

help:
	@printf "llama.cpp RPC Docker MVP A\n\n"
	@printf "Commands:\n"
	@printf "  make install  Install the typed Python CLI locally\n"
	@printf "  make setup    Copy .env.example to .env if missing\n"
	@printf "  make model    Download the small GGUF model\n"
	@printf "  make model-qwen Download Qwen2.5 0.5B Q4_K_M\n"
	@printf "  make build    Build the llama.cpp Docker image\n"
	@printf "  make up       Start the three containers\n"
	@printf "  make check    Verify workers and RPC devices\n"
	@printf "  make test     Run a streaming chat request\n"
	@printf "  make bench    Run the Python streaming benchmark\n"
	@printf "  make compare  Compare baseline, RPC 1 worker, and RPC 2 workers\n"
	@printf "  make stress   Run the POC A.2 stress benchmark matrix\n"
	@printf "  make logs     Follow Docker Compose logs\n"
	@printf "  make down     Stop all containers\n"

install:
	python3 -m pip install -r requirements.txt

setup:
	python3 -m llm_rpc_mvp setup

model:
	python3 -m llm_rpc_mvp models download smollm2-135m

model-qwen:
	python3 -m llm_rpc_mvp models download qwen-0.5b

build:
	python3 -m llm_rpc_mvp build

up:
	python3 -m llm_rpc_mvp up

down:
	python3 -m llm_rpc_mvp down

restart: down up

logs:
	python3 -m llm_rpc_mvp logs

ps:
	python3 -m llm_rpc_mvp ps

check:
	python3 -m llm_rpc_mvp check

test:
	python3 -m llm_rpc_mvp test

bench:
	python3 -m llm_rpc_mvp bench

compare:
	python3 -m llm_rpc_mvp bench-compare

stress:
	python3 -m llm_rpc_mvp bench-stress

clean:
	python3 -m llm_rpc_mvp down
