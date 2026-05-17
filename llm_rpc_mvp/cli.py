from __future__ import annotations

from pathlib import Path
from typing import Optional

import httpx
import typer
from rich.panel import Panel

from llm_rpc_mvp import __version__
from llm_rpc_mvp.core import (
    DEFAULT_BENCH_PROMPT,
    DEFAULT_STRESS_PROMPT,
    KNOWN_MODELS,
    CommandError,
    benchmark,
    chat_url,
    check_stack,
    compose,
    compare_benchmarks,
    console,
    download_model,
    ensure_env,
    find_project_root,
    inspect_gguf,
    load_config,
    print_benchmark,
    print_benchmark_comparison,
    print_gguf_report,
    print_health,
    print_models,
    print_stress_report,
    parse_csv_values,
    parse_int_csv,
    require_docker,
    require_model,
    resolve_model,
    run_stress_benchmark,
    select_model,
    stream_chat,
)
from llm_rpc_mvp.types import ChatCompletionRequest, ChatMessage

app = typer.Typer(add_completion=False, help="Local typed CLI for the llama.cpp RPC MVP.")
models_app = typer.Typer(add_completion=False, help="Download and select small GGUF models.")
app.add_typer(models_app, name="models")


def fail(message: str) -> None:
    console.print(f"[red]Error:[/red] {message}")
    raise typer.Exit(1)


def run_action(action) -> None:
    try:
        action()
    except (CommandError, RuntimeError, ValueError, httpx.HTTPError) as exc:
        fail(str(exc))


def project():
    paths = find_project_root()
    return paths, load_config(paths)


@app.callback(invoke_without_command=True)
def root(ctx: typer.Context, version: bool = typer.Option(False, "--version")) -> None:
    if version:
        console.print(f"llm-rpc-mvp-a {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        console.print(ctx.get_help())
        raise typer.Exit()


@app.command()
def doctor() -> None:
    """Check local prerequisites and show the active config."""

    def action() -> None:
        paths, config = project()
        created = ensure_env(paths)
        require_docker(paths)
        model_path = config.host_model_path(paths)

        console.print(Panel.fit(str(paths.root), title="Project root"))
        console.print("Created .env" if created else ".env already exists")
        console.print(f"Model: {config.model_path}")
        console.print(f"Host file: {model_path} ({'present' if model_path.exists() else 'missing'})")
        console.print(f"RPC workers: {config.rpc_workers_string}")
        console.print(f"Tensor split: {config.tensor_split or '(disabled)'}")

    run_action(action)


@app.command()
def setup() -> None:
    """Create .env from .env.example if needed."""

    paths = find_project_root()
    console.print("Created .env" if ensure_env(paths) else ".env already exists")


@app.command()
def build() -> None:
    """Build the llama.cpp Docker image."""

    def action() -> None:
        paths, _ = project()
        ensure_env(paths)
        require_docker(paths)
        compose(paths, "build")

    run_action(action)


@app.command()
def up(build_image: bool = typer.Option(True, "--build/--no-build")) -> None:
    """Start llama-server and the two RPC workers."""

    def action() -> None:
        paths, config = project()
        ensure_env(paths)
        require_docker(paths)
        require_model(paths, config)
        args = ["up", "-d"]
        if build_image:
            args.insert(1, "--build")
        compose(paths, *args)
        compose(paths, "ps")

    run_action(action)


@app.command()
def down() -> None:
    """Stop all containers."""

    def action() -> None:
        paths, _ = project()
        require_docker(paths)
        compose(paths, "down", "--remove-orphans")

    run_action(action)


@app.command()
def ps() -> None:
    """Show Docker Compose status."""

    def action() -> None:
        paths, _ = project()
        require_docker(paths)
        compose(paths, "ps")

    run_action(action)


@app.command()
def logs(
    service: Optional[str] = typer.Argument(None),
    follow: bool = typer.Option(True, "--follow/--no-follow"),
) -> None:
    """Show logs for all services or one service."""

    def action() -> None:
        paths, _ = project()
        require_docker(paths)
        args = ["logs", "-f" if follow else "--tail=200"]
        if service:
            args.append(service)
        compose(paths, *args)

    run_action(action)


@app.command()
def check(timeout: int = 120) -> None:
    """Verify container health and RPC worker wiring."""

    def action() -> None:
        paths, config = project()
        require_docker(paths)
        report = check_stack(paths, config, timeout_seconds=timeout)
        print_health(report)
        if not report.ok:
            raise RuntimeError("Stack check failed.")
        console.print("[green]Check complete.[/green]")

    run_action(action)


@app.command()
def test(
    prompt: str = "Réponds uniquement en français. Explique en une phrase ce qu'est un worker RPC.",
    max_tokens: int = 64,
    base_url: Optional[str] = None,
) -> None:
    """Send one streamed chat request."""

    def action() -> None:
        _, config = project()
        url = chat_url(base_url or config.openai_base_url)
        request = ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content="Tu es un assistant technique francophone."),
                ChatMessage(role="user", content=prompt),
            ],
            max_tokens=max_tokens,
        )
        console.print(f"[dim]POST {url}[/dim]\n")
        result = stream_chat(url, request, on_text=lambda text: console.print(text, end=""))
        console.print(f"\n\n[green]OK[/green] chunks={result.stream_chunks} chars={result.text_chars} total={result.total_seconds:.3f}s")

    run_action(action)


@app.command()
def bench(
    prompt: str = DEFAULT_BENCH_PROMPT,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    base_url: Optional[str] = None,
    timeout: int = 600,
) -> None:
    """Run a simple streaming benchmark."""

    def action() -> None:
        _, config = project()
        result = benchmark(
            base_url or config.openai_base_url,
            prompt=prompt,
            max_tokens=max_tokens,
            timeout=timeout,
            temperature=temperature,
            top_p=top_p,
        )
        print_benchmark(result)

    run_action(action)


@app.command("bench-compare")
def bench_compare(
    prompt: str = DEFAULT_BENCH_PROMPT,
    max_tokens: int = 128,
    runs: int = 10,
    temperature: float = 0.0,
    top_p: float = 1.0,
    timeout: int = 600,
    include_four_workers: bool = typer.Option(False, "--include-four-workers"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir"),
) -> None:
    """Compare baseline, RPC 1 worker, RPC 2 workers, and optionally RPC 4 workers."""

    def action() -> None:
        paths, config = project()
        require_docker(paths)
        require_model(paths, config)
        report, result_dir = compare_benchmarks(
            paths,
            config,
            include_four_workers=include_four_workers,
            prompt=prompt,
            max_tokens=max_tokens,
            timeout=timeout,
            runs_per_mode=runs,
            temperature=temperature,
            top_p=top_p,
            output_dir=output_dir,
        )
        print_benchmark_comparison(report, result_dir)

    run_action(action)


@app.command("bench-stress")
def bench_stress(
    models: str = typer.Option("qwen2.5-0.5b,smollm2-135m", "--models"),
    max_tokens: str = typer.Option("32,128,256,512", "--max-tokens", "--max-token-set"),
    runs: int = typer.Option(5, "--runs"),
    warmup_runs: int = typer.Option(1, "--warmup-runs"),
    prompt: str = DEFAULT_STRESS_PROMPT,
    temperature: float = 0.0,
    top_p: float = 1.0,
    timeout: int = 600,
    include_four_workers: bool = typer.Option(False, "--include-four-workers"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir"),
) -> None:
    """Run the POC A.2 stress matrix with warmup and measured runs."""

    def action() -> None:
        paths, config = project()
        require_docker(paths)
        require_model(paths, config)
        report, result_dir = run_stress_benchmark(
            paths,
            config,
            model_ids=parse_csv_values(models),
            max_tokens_values=parse_int_csv(max_tokens),
            warm_runs_per_case=runs,
            warmup_runs_per_case=warmup_runs,
            include_four_workers=include_four_workers,
            prompt=prompt,
            temperature=temperature,
            top_p=top_p,
            timeout=timeout,
            output_dir=output_dir,
        )
        print_stress_report(report, result_dir)

    run_action(action)


@models_app.command("list")
def models_list() -> None:
    """List known model presets."""

    print_models()


@models_app.command("download")
def models_download(
    model_id: str = typer.Argument("qwen2.5-0.5b"),
    force: bool = typer.Option(False, "--force"),
    use: bool = typer.Option(True, "--use/--no-use"),
) -> None:
    """Download a known GGUF model into ./models."""

    def action() -> None:
        paths = find_project_root()
        ensure_env(paths)
        model = resolve_model(model_id)
        result = download_model(paths, model, force=force)
        console.print(f"{'Downloaded' if result.downloaded else 'Already present'}: {result.target}")
        console.print(f"SHA-256: {'ok' if result.verified else 'not checked'}")
        if use:
            console.print(f"MODEL_PATH={select_model(paths, model)}")

    run_action(action)


@models_app.command("inspect")
def models_inspect(
    model: str = typer.Argument("current"),
    shards: int = typer.Option(4, "--shards", min=1),
    json_output: Optional[Path] = typer.Option(None, "--json-output"),
) -> None:
    """Inspect a local GGUF file and build a theoretical layer sharding plan."""

    def action() -> None:
        paths, config = project()
        if model == "current":
            model_path = config.host_model_path(paths)
        else:
            try:
                model_path = resolve_model(model).target_path(paths)
            except ValueError:
                raw_path = Path(model).expanduser()
                model_path = raw_path if raw_path.is_absolute() else paths.root / raw_path

        report = inspect_gguf(model_path, shards=shards)
        print_gguf_report(report)
        if json_output:
            output_path = json_output.expanduser()
            if not output_path.is_absolute():
                output_path = paths.root / output_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            console.print(f"JSON report: {output_path}")

    run_action(action)


@models_app.command("use")
def models_use(model_id: str = typer.Argument(...)) -> None:
    """Select an already downloaded model in .env."""

    def action() -> None:
        paths = find_project_root()
        ensure_env(paths)
        model = resolve_model(model_id)
        if not model.target_path(paths).is_file():
            raise RuntimeError(f"Model is not downloaded yet: {model.target_path(paths)}")
        console.print(f"MODEL_PATH={select_model(paths, model)}")

    run_action(action)


@models_app.command("current")
def models_current() -> None:
    """Show the currently configured model."""

    paths, config = project()
    console.print(f"MODEL_PATH={config.model_path}")
    console.print(f"Host file: {config.host_model_path(paths)}")


def main() -> None:
    app(prog_name="llm-rpc-mvp")


if __name__ == "__main__":
    main()
