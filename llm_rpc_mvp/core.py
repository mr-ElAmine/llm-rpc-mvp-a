from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import time
from datetime import datetime, timezone
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import median
from typing import Any, Optional

import httpx
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TimeRemainingColumn, TransferSpeedColumn
from rich.table import Table

from llm_rpc_mvp.types import (
    BenchmarkComparisonReport,
    BenchmarkMode,
    BenchmarkModeSummary,
    BenchmarkModelTarget,
    BenchmarkResult,
    BenchmarkRunRecord,
    ChatCompletionRequest,
    ChatMessage,
    ChatStreamEvent,
    DownloadResult,
    DownloadableModel,
    GgufInspectionReport,
    GgufLayerStats,
    GgufShardPlanItem,
    GgufTensorInfo,
    HealthReport,
    MetricStats,
    ProjectPaths,
    RpcEndpoint,
    RpcLogCheck,
    RuntimeConfig,
    ServiceHealth,
    DockerStatsSample,
    StressBenchmarkCase,
    StressBenchmarkCaseSummary,
    StressBenchmarkReport,
    StressBenchmarkRun,
    StreamResult,
)

console = Console()

ENV_TO_FIELD = {
    "MODEL_PATH": "model_path",
    "RPC_WORKERS": "rpc_workers",
    "TENSOR_SPLIT": "tensor_split",
    "N_GPU_LAYERS": "n_gpu_layers",
    "CTX_SIZE": "ctx_size",
    "PARALLEL": "parallel",
    "LLAMA_THREADS": "llama_threads",
    "RPC_THREADS": "rpc_threads",
    "LLAMA_CPP_REF": "llama_cpp_ref",
    "LLAMA_BUILD_JOBS": "llama_build_jobs",
    "OPENAI_BASE_URL": "openai_base_url",
}

GGUF_VALUE_TYPE_SIZES = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}

GGUF_VALUE_FORMATS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    31: "TQ1_0",
    32: "TQ2_0",
    33: "MXFP4",
}

LAYER_NAME_RE = re.compile(r"(?:^|\.)(?:blk|layers?)\.(\d+)(?:\.|$)")

DEFAULT_BENCH_PROMPT = (
    "Réponds uniquement en français. Explique en deux phrases ce qu'est "
    "un worker RPC dans une architecture LLM distribuée."
)

DEFAULT_STRESS_PROMPT = (
    "Écris en français une liste numérotée de 80 points sur les workers RPC "
    "dans une architecture d'inférence LLM distribuée. Chaque point doit être "
    "une phrase complète et expliquer un détail concret : rôle du worker RPC, "
    "répartition du calcul, limites de Docker CPU, latence réseau, métriques "
    "TTFT, débit, warmup, fallback, scheduling et sécurité. Ne fais pas "
    "d'introduction ni de conclusion. Continue jusqu'au point 80."
)

KNOWN_MODELS = [
    DownloadableModel(
        id="smollm2-135m",
        aliases=["default", "smol", "smollm"],
        display_name="SmolLM2 135M Instruct Q4_K_M",
        repo="bartowski/SmolLM2-135M-Instruct-GGUF",
        filename="SmolLM2-135M-Instruct-Q4_K_M.gguf",
        target_name="model.gguf",
        url="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf",
        sha256="2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
        size_mb=101,
        notes="Tiny and fast, best for smoke tests.",
    ),
    DownloadableModel(
        id="qwen2.5-0.5b",
        aliases=["qwen", "qwen-0.5b", "qwen2.5"],
        display_name="Qwen2.5 0.5B Instruct Q4_K_M",
        repo="bartowski/Qwen2.5-0.5B-Instruct-GGUF",
        filename="Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        target_name="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        url="https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/41ba88dbac95fed2528c92514c131d73eb5a174b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        sha256="6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653",
        size_mb=379,
        notes="Better demo quality, still small enough for CPU-only Docker.",
    ),
]


class CommandError(RuntimeError):
    pass


def find_project_root() -> ProjectPaths:
    for start in [Path.cwd(), Path(__file__).resolve().parents[1]]:
        for current in [start.resolve(), *start.resolve().parents]:
            if (current / "docker-compose.yml").is_file() and (current / "Dockerfile.llama").is_file():
                return ProjectPaths(root=current)
    raise RuntimeError("Run this command from the llm-rpc-mvp-a project directory.")


def read_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_config(paths: ProjectPaths) -> RuntimeConfig:
    values = read_dotenv(paths.env_example_file)
    values.update(read_dotenv(paths.env_file))
    for env_key in ENV_TO_FIELD:
        if env_key in os.environ:
            values[env_key] = os.environ[env_key]
    return RuntimeConfig.model_validate(
        {field: values[key] for key, field in ENV_TO_FIELD.items() if key in values}
    )


def ensure_env(paths: ProjectPaths) -> bool:
    if paths.env_file.exists():
        return False
    paths.env_file.write_text(paths.env_example_file.read_text(encoding="utf-8"), encoding="utf-8")
    return True


def set_env_value(paths: ProjectPaths, key: str, value: str) -> None:
    lines = paths.env_file.read_text(encoding="utf-8").splitlines() if paths.env_file.exists() else []
    next_lines: list[str] = []
    replaced = False
    for line in lines:
        if line.strip().startswith(f"{key}="):
            next_lines.append(f"{key}={value}")
            replaced = True
        else:
            next_lines.append(line)
    if not replaced:
        next_lines.extend(["", f"{key}={value}"])
    paths.env_file.write_text("\n".join(next_lines).strip() + "\n", encoding="utf-8")


def run(
    args: Sequence[str],
    paths: ProjectPaths,
    *,
    capture: bool = False,
    check: bool = True,
    env: Optional[dict[str, str]] = None,
) -> str:
    result = subprocess.run(
        list(args),
        cwd=paths.root,
        env={**os.environ, **(env or {})},
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        check=False,
    )
    if check and result.returncode != 0:
        details = (result.stderr or result.stdout or "").strip()
        raise CommandError(f"{' '.join(args)} failed\n{details}")
    return result.stdout or ""


def compose(
    paths: ProjectPaths,
    *args: str,
    capture: bool = False,
    check: bool = True,
    env: Optional[dict[str, str]] = None,
) -> str:
    return run(["docker", "compose", *args], paths, capture=capture, check=check, env=env)


def command_ok(args: Sequence[str], paths: ProjectPaths) -> bool:
    result = subprocess.run(
        list(args),
        cwd=paths.root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def require_docker(paths: ProjectPaths) -> None:
    if not shutil.which("docker"):
        raise CommandError("Docker is not installed or not available in PATH.")
    run(["docker", "compose", "version"], paths, capture=True)
    run(["docker", "info"], paths, capture=True)


def require_model(paths: ProjectPaths, config: RuntimeConfig) -> None:
    model_path = config.host_model_path(paths)
    if not model_path.is_file() or model_path.stat().st_size == 0:
        raise RuntimeError(
            f"Missing model file: {model_path}\n"
            "Run: python -m llm_rpc_mvp models download qwen-0.5b"
        )


def resolve_model(model_id: str) -> DownloadableModel:
    wanted = model_id.strip().lower()
    for model in KNOWN_MODELS:
        if wanted in {model.id.lower(), *(alias.lower() for alias in model.aliases)}:
            return model
    known = ", ".join(model.id for model in KNOWN_MODELS)
    raise ValueError(f"Unknown model '{model_id}'. Known models: {known}")


def container_model_path(model: DownloadableModel) -> str:
    return f"/models/{model.target_name}"


def benchmark_model_target(model: DownloadableModel) -> BenchmarkModelTarget:
    return BenchmarkModelTarget(
        id=model.id,
        display_name=model.display_name,
        model_path=container_model_path(model),
    )


def parse_csv_values(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_int_csv(value: str) -> list[int]:
    numbers = [int(item) for item in parse_csv_values(value)]
    if not numbers:
        raise ValueError("At least one integer value is required.")
    return numbers


def align_offset(offset: int, alignment: int) -> int:
    remainder = offset % alignment
    return offset if remainder == 0 else offset + alignment - remainder


class GgufReader:
    def __init__(self, path: Path) -> None:
        self.handle = path.open("rb")

    def close(self) -> None:
        self.handle.close()

    def tell(self) -> int:
        return self.handle.tell()

    def read_exact(self, size: int) -> bytes:
        data = self.handle.read(size)
        if len(data) != size:
            raise ValueError("Unexpected end of GGUF file.")
        return data

    def read_u32(self) -> int:
        return struct.unpack("<I", self.read_exact(4))[0]

    def read_u64(self) -> int:
        return struct.unpack("<Q", self.read_exact(8))[0]

    def read_string(self, *, keep: bool = True) -> str:
        size = self.read_u64()
        if keep:
            return self.read_exact(size).decode("utf-8", errors="replace")
        self.handle.seek(size, os.SEEK_CUR)
        return ""

    def skip_value(self, value_type: int) -> None:
        if value_type == 8:
            self.read_string(keep=False)
            return
        if value_type == 9:
            element_type = self.read_u32()
            count = self.read_u64()
            for _ in range(count):
                self.skip_value(element_type)
            return
        size = GGUF_VALUE_TYPE_SIZES.get(value_type)
        if size is None:
            raise ValueError(f"Unsupported GGUF metadata value type: {value_type}")
        self.handle.seek(size, os.SEEK_CUR)

    def read_value(self, value_type: int) -> Any:
        if value_type == 8:
            return self.read_string()
        if value_type == 9:
            element_type = self.read_u32()
            count = self.read_u64()
            if count <= 64:
                return [self.read_value(element_type) for _ in range(count)]
            for _ in range(count):
                self.skip_value(element_type)
            return {"array_type": element_type, "count": count}
        value_format = GGUF_VALUE_FORMATS.get(value_type)
        if value_format is None:
            raise ValueError(f"Unsupported GGUF metadata value type: {value_type}")
        return struct.unpack(value_format, self.read_exact(struct.calcsize(value_format)))[0]


def block_count_from_metadata(metadata: dict[str, Any], architecture: Optional[str]) -> Optional[int]:
    keys = []
    if architecture:
        keys.append(f"{architecture}.block_count")
    keys.extend(key for key in metadata if key.endswith(".block_count"))
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, int):
            return value
    return None


def layer_index_from_tensor_name(name: str) -> Optional[int]:
    match = LAYER_NAME_RE.search(name)
    return int(match.group(1)) if match else None


def build_shard_plan(layers: list[GgufLayerStats], shard_count: int) -> list[GgufShardPlanItem]:
    if not layers:
        return []
    usable_shards = min(max(1, shard_count), len(layers))
    total_bytes = sum(layer.bytes for layer in layers)
    plan: list[GgufShardPlanItem] = []
    start_index = 0

    for shard_index in range(usable_shards):
        remaining_shards = usable_shards - shard_index
        if remaining_shards == 1:
            selected = layers[start_index:]
            end_index = len(layers)
        else:
            remaining_layers = layers[start_index:]
            target = sum(layer.bytes for layer in remaining_layers) / remaining_shards
            selected_bytes = 0
            end_index = start_index
            max_end_exclusive = len(layers) - (remaining_shards - 1)
            while end_index < max_end_exclusive:
                next_bytes = layers[end_index].bytes
                if selected_bytes and abs((selected_bytes + next_bytes) - target) > abs(selected_bytes - target):
                    break
                selected_bytes += next_bytes
                end_index += 1
            selected = layers[start_index:end_index]

        shard_bytes = sum(layer.bytes for layer in selected)
        tensor_count = sum(layer.tensor_count for layer in selected)
        layer_indexes = [layer.layer_index for layer in selected if layer.layer_index is not None]
        plan.append(
            GgufShardPlanItem(
                shard_index=shard_index,
                layer_start=min(layer_indexes),
                layer_end=max(layer_indexes),
                layer_count=len(selected),
                tensor_count=tensor_count,
                bytes=shard_bytes,
                percent_of_layer_bytes=(shard_bytes / total_bytes * 100 if total_bytes else 0.0),
            )
        )
        start_index = end_index

    return plan


def inspect_gguf(path: Path, *, shards: int = 4) -> GgufInspectionReport:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF model not found: {path}")

    reader = GgufReader(path)
    try:
        magic = reader.read_exact(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")

        version = reader.read_u32()
        tensor_count = reader.read_u64()
        metadata_count = reader.read_u64()

        metadata: dict[str, Any] = {}
        for _ in range(metadata_count):
            key = reader.read_string()
            value_type = reader.read_u32()
            metadata[key] = reader.read_value(value_type)

        raw_tensors: list[tuple[str, list[int], int, int]] = []
        for _ in range(tensor_count):
            name = reader.read_string()
            dimension_count = reader.read_u32()
            dimensions = [reader.read_u64() for _ in range(dimension_count)]
            ggml_type = reader.read_u32()
            offset = reader.read_u64()
            raw_tensors.append((name, dimensions, ggml_type, offset))

        alignment_value = metadata.get("general.alignment", 32)
        alignment = int(alignment_value) if isinstance(alignment_value, int) else 32
        data_start = align_offset(reader.tell(), alignment)
    finally:
        reader.close()

    file_bytes = path.stat().st_size
    sorted_raw_tensors = sorted(raw_tensors, key=lambda item: item[3])
    tensor_sizes: dict[str, int] = {}
    for index, (name, _dimensions, _ggml_type, offset) in enumerate(sorted_raw_tensors):
        absolute_offset = data_start + offset
        next_absolute_offset = (
            data_start + sorted_raw_tensors[index + 1][3]
            if index + 1 < len(sorted_raw_tensors)
            else file_bytes
        )
        tensor_sizes[name] = max(0, next_absolute_offset - absolute_offset)

    tensors = [
        GgufTensorInfo(
            name=name,
            dimensions=dimensions,
            ggml_type=ggml_type,
            ggml_type_name=GGML_TYPE_NAMES.get(ggml_type, f"type_{ggml_type}"),
            offset=offset,
            bytes=tensor_sizes.get(name, 0),
            layer_index=layer_index_from_tensor_name(name),
        )
        for name, dimensions, ggml_type, offset in raw_tensors
    ]

    layers: list[GgufLayerStats] = []
    layer_indexes = sorted({tensor.layer_index for tensor in tensors if tensor.layer_index is not None})
    for layer_index in layer_indexes:
        layer_tensors = [tensor for tensor in tensors if tensor.layer_index == layer_index]
        layers.append(
            GgufLayerStats(
                layer_index=layer_index,
                label=f"layer {layer_index}",
                tensor_count=len(layer_tensors),
                bytes=sum(tensor.bytes for tensor in layer_tensors),
            )
        )

    non_layer_tensors = [tensor for tensor in tensors if tensor.layer_index is None]
    non_layer = GgufLayerStats(
        label="non-layer tensors",
        tensor_count=len(non_layer_tensors),
        bytes=sum(tensor.bytes for tensor in non_layer_tensors),
    )
    layer_bytes = sum(layer.bytes for layer in layers)
    architecture = metadata.get("general.architecture")

    return GgufInspectionReport(
        path=path,
        file_bytes=file_bytes,
        version=version,
        architecture=architecture if isinstance(architecture, str) else None,
        block_count=block_count_from_metadata(metadata, architecture if isinstance(architecture, str) else None),
        alignment=alignment,
        metadata_count=metadata_count,
        tensor_count=tensor_count,
        layer_count=len(layers),
        layer_bytes=layer_bytes,
        non_layer_bytes=non_layer.bytes,
        layers=layers,
        non_layer=non_layer,
        shard_plan=build_shard_plan(layers, shards),
        tensors=tensors,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(paths: ProjectPaths, model: DownloadableModel, *, force: bool = False) -> DownloadResult:
    target = model.target_path(paths)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0 and not force:
        actual = sha256_file(target)
        verified = actual == model.sha256 if model.sha256 else None
        if verified is False:
            raise ValueError(f"SHA-256 mismatch for {target}\nexpected: {model.sha256}\nactual:   {actual}")
        return DownloadResult(model=model, target=target, downloaded=False, verified=verified, sha256=actual, bytes_written=target.stat().st_size)

    temp = target.with_suffix(target.suffix + ".part")
    temp.unlink(missing_ok=True)
    written = 0
    with httpx.stream("GET", str(model.url), follow_redirects=True, timeout=600.0) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0) or None
        with Progress("[progress.description]{task.description}", BarColumn(), DownloadColumn(), TransferSpeedColumn(), TimeRemainingColumn()) as progress:
            task = progress.add_task(f"Downloading {model.id}", total=total)
            with temp.open("wb") as handle:
                for chunk in response.iter_bytes():
                    if chunk:
                        handle.write(chunk)
                        written += len(chunk)
                        progress.update(task, advance=len(chunk))

    actual = sha256_file(temp)
    verified = actual == model.sha256 if model.sha256 else None
    if verified is False:
        temp.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {temp}\nexpected: {model.sha256}\nactual:   {actual}")
    temp.replace(target)
    return DownloadResult(model=model, target=target, downloaded=True, verified=verified, sha256=actual, bytes_written=written)


def select_model(paths: ProjectPaths, model: DownloadableModel) -> str:
    container_path = f"/models/{model.target_name}"
    set_env_value(paths, "MODEL_PATH", container_path)
    return container_path


def service_health(paths: ProjectPaths, service: str) -> ServiceHealth:
    container_id = compose(paths, "ps", "-q", service, capture=True, check=False).strip()
    if not container_id:
        return ServiceHealth(service=service)
    health = run(
        ["docker", "inspect", "--format", "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}", container_id],
        paths,
        capture=True,
    ).strip()
    return ServiceHealth(service=service, container_id=container_id, health=health, healthy=health == "healthy")


def wait_for_health(paths: ProjectPaths, service: str, timeout_seconds: int) -> ServiceHealth:
    start = time.monotonic()
    current = service_health(paths, service)
    while time.monotonic() - start < timeout_seconds:
        current = service_health(paths, service)
        if current.healthy:
            return current
        time.sleep(2)
    return current


def check_stack(paths: ProjectPaths, config: RuntimeConfig, timeout_seconds: int = 120) -> HealthReport:
    services = [wait_for_health(paths, service, timeout_seconds) for service in ["rpc-worker-1", "rpc-worker-2", "llama-server"]]
    for service in services:
        if service.service.startswith("rpc-worker") and service.healthy:
            service.pid1_alive = command_ok(["docker", "compose", "exec", "-T", service.service, "bash", "-lc", "kill -0 1"], paths)

    logs = compose(paths, "logs", "--no-log-prefix", "--tail=250", "llama-server", capture=True, check=False)
    rpc_checks = [
        RpcLogCheck(label=f"RPC{index}", endpoint=worker.address, found=bool(re.search(rf"RPC{index}.*{re.escape(worker.address)}", logs)))
        for index, worker in enumerate(config.rpc_workers)
    ]
    return HealthReport(services=services, rpc_log_checks=rpc_checks, ok=all(s.healthy for s in services) and all(c.found for c in rpc_checks))


def chat_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/v1/chat/completions"


def stream_chat(url: str, request: ChatCompletionRequest, on_text: Optional[Callable[[str], None]] = None, timeout: float = 600.0) -> StreamResult:
    chunks = 0
    text_parts: list[str] = []
    timings = None
    start = time.perf_counter()
    first_chunk = None
    first_content = None

    with httpx.stream("POST", url, json=request.model_dump(exclude_none=True), timeout=timeout) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            line = line.strip()
            if not line or not line.startswith("data:"):
                continue
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                break
            chunks += 1
            first_chunk = first_chunk or time.perf_counter()
            event = ChatStreamEvent.model_validate_json(data)
            timings = event.timings or timings
            for choice in event.choices:
                content = choice.delta.content
                if content:
                    first_content = first_content or time.perf_counter()
                    text_parts.append(content)
                    if on_text:
                        on_text(content)

    end = time.perf_counter()
    text = "".join(text_parts)
    return StreamResult(
        url=url,
        text=text,
        stream_chunks=chunks,
        text_chars=len(text),
        total_seconds=end - start,
        ttft_first_chunk_seconds=None if first_chunk is None else first_chunk - start,
        ttft_content_seconds=None if first_content is None else first_content - start,
        server_timings=timings,
    )


def benchmark(
    base_url: str,
    prompt: str = DEFAULT_BENCH_PROMPT,
    max_tokens: int = 128,
    timeout: int = 600,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> BenchmarkResult:
    request = ChatCompletionRequest(
        messages=[
            ChatMessage(role="system", content="Tu es un assistant technique francophone. Réponds simplement."),
            ChatMessage(role="user", content=prompt),
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    result = stream_chat(chat_url(base_url), request, timeout=timeout)
    approx_tokens = max(1, round(result.text_chars / 4)) if result.text else 0
    generation_start = result.ttft_content_seconds or result.ttft_first_chunk_seconds or 0
    generation_time = result.total_seconds - generation_start
    return BenchmarkResult(
        request=request,
        url=result.url,
        prompt=prompt,
        ttft_first_chunk_seconds=result.ttft_first_chunk_seconds,
        ttft_content_seconds=result.ttft_content_seconds,
        total_seconds=result.total_seconds,
        stream_chunks=result.stream_chunks,
        text_chars=result.text_chars,
        approximate_tokens=approx_tokens,
        approximate_tokens_per_second=(approx_tokens / generation_time if generation_time > 0 and approx_tokens else 0.0),
        server_timings=result.server_timings,
        received_text=result.text,
    )


def benchmark_modes(include_four_workers: bool = False) -> list[BenchmarkMode]:
    modes = [
        BenchmarkMode(
            id="baseline",
            label="baseline",
            rpc_workers=[],
            tensor_split=None,
            n_gpu_layers=0,
            note="llama-server only",
        ),
        BenchmarkMode(
            id="rpc1",
            label="RPC 1 worker",
            rpc_workers=[RpcEndpoint(host="rpc-worker-1")],
            tensor_split="1,1",
            n_gpu_layers=999,
            note="local CPU + RPC0",
        ),
        BenchmarkMode(
            id="rpc2",
            label="RPC 2 workers",
            rpc_workers=[RpcEndpoint(host="rpc-worker-1"), RpcEndpoint(host="rpc-worker-2")],
            tensor_split="1,1,1",
            n_gpu_layers=999,
            note="local CPU + RPC0 + RPC1",
        ),
    ]
    if include_four_workers:
        modes.append(
            BenchmarkMode(
                id="rpc4",
                label="RPC 4 workers",
                rpc_workers=[
                    RpcEndpoint(host="rpc-worker-1"),
                    RpcEndpoint(host="rpc-worker-2"),
                    RpcEndpoint(host="rpc-worker-3"),
                    RpcEndpoint(host="rpc-worker-4"),
                ],
                tensor_split="1,1,1,1,1",
                n_gpu_layers=999,
                note="optional local scaling test",
            )
        )
    return modes


def mode_env(mode: BenchmarkMode) -> dict[str, str]:
    return {
        "RPC_WORKERS": mode.rpc_workers_string,
        "TENSOR_SPLIT": mode.tensor_split or "",
        "N_GPU_LAYERS": str(mode.n_gpu_layers),
    }


def mode_env_for_model(mode: BenchmarkMode, model_path: str) -> dict[str, str]:
    values = mode_env(mode)
    values["MODEL_PATH"] = model_path
    return values


def start_workers_for_mode(paths: ProjectPaths, mode: BenchmarkMode, *, build: bool = False) -> None:
    if not mode.rpc_workers:
        return

    base_args = ["up", "-d"]
    if build:
        base_args.insert(1, "--build")

    regular_workers = [worker.host for worker in mode.rpc_workers if worker.host in {"rpc-worker-1", "rpc-worker-2"}]
    if regular_workers:
        compose(paths, *base_args, *regular_workers)

    extra_workers = [worker.host for worker in mode.rpc_workers if worker.host in {"rpc-worker-3", "rpc-worker-4"}]
    if extra_workers:
        compose(paths, "--profile", "four-workers", *base_args, *extra_workers)


def wait_for_rpc_logs(paths: ProjectPaths, mode: BenchmarkMode, timeout_seconds: int = 60) -> Optional[bool]:
    if not mode.rpc_workers:
        return None

    start = time.monotonic()
    while time.monotonic() - start < timeout_seconds:
        logs = compose(paths, "logs", "--no-log-prefix", "--tail=250", "llama-server", capture=True, check=False)
        found = [
            bool(re.search(rf"RPC{index}.*{re.escape(worker.address)}", logs))
            for index, worker in enumerate(mode.rpc_workers)
        ]
        if all(found):
            return True
        time.sleep(2)
    return False


def restart_llama_for_mode(paths: ProjectPaths, mode: BenchmarkMode, *, timeout_seconds: int = 120) -> Optional[bool]:
    env = mode_env(mode)
    start_workers_for_mode(paths, mode)
    compose(paths, "up", "-d", "--force-recreate", "llama-server", env=env)

    health = wait_for_health(paths, "llama-server", timeout_seconds)
    if not health.healthy:
        raise RuntimeError(f"llama-server did not become healthy for mode {mode.id}")
    return wait_for_rpc_logs(paths, mode)


def restart_llama_for_case(paths: ProjectPaths, case: StressBenchmarkCase, *, timeout_seconds: int = 120) -> Optional[bool]:
    env = mode_env_for_model(case.mode, case.model.model_path)
    start_workers_for_mode(paths, case.mode)
    compose(paths, "up", "-d", "--force-recreate", "llama-server", env=env)

    health = wait_for_health(paths, "llama-server", timeout_seconds)
    if not health.healthy:
        raise RuntimeError(f"llama-server did not become healthy for case {case.id}")
    return wait_for_rpc_logs(paths, case.mode)


def timing_number(result: BenchmarkResult, key: str) -> Optional[float]:
    if not result.server_timings:
        return None
    value = result.server_timings.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def metric_stats(values: list[Optional[float]]) -> MetricStats:
    numbers = [value for value in values if value is not None]
    if not numbers:
        return MetricStats()
    return MetricStats(median=median(numbers), minimum=min(numbers), maximum=max(numbers))


def is_early_stop(predicted_tokens: MetricStats, requested_max_tokens: int) -> bool:
    if predicted_tokens.median is None:
        return True
    return predicted_tokens.median < requested_max_tokens * 0.9


def summarize_mode_runs(mode: BenchmarkMode, records: list[BenchmarkRunRecord]) -> BenchmarkModeSummary:
    results = [record.result for record in records]
    return BenchmarkModeSummary(
        mode=mode,
        runs=len(records),
        ttft_content_seconds=metric_stats([result.ttft_content_seconds for result in results]),
        total_seconds=metric_stats([result.total_seconds for result in results]),
        predicted_per_second=metric_stats([timing_number(result, "predicted_per_second") for result in results]),
        prompt_per_second=metric_stats([timing_number(result, "prompt_per_second") for result in results]),
        predicted_tokens=metric_stats([timing_number(result, "predicted_n") for result in results]),
    )


def default_benchmark_output_dir(paths: ProjectPaths) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return paths.root / "benchmark-results" / stamp


def default_stress_output_dir(paths: ProjectPaths) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return paths.root / "benchmarks" / "results" / stamp


def compare_benchmarks(
    paths: ProjectPaths,
    config: RuntimeConfig,
    *,
    include_four_workers: bool = False,
    prompt: str = DEFAULT_BENCH_PROMPT,
    max_tokens: int = 128,
    timeout: int = 600,
    runs_per_mode: int = 10,
    temperature: float = 0.0,
    top_p: float = 1.0,
    output_dir: Optional[Path] = None,
) -> tuple[BenchmarkComparisonReport, Path]:
    run_records: list[BenchmarkRunRecord] = []
    summaries: list[BenchmarkModeSummary] = []
    modes = benchmark_modes(include_four_workers=include_four_workers)
    result_dir = output_dir or default_benchmark_output_dir(paths)
    result_dir.mkdir(parents=True, exist_ok=True)

    try:
        for mode in modes:
            console.print(f"[bold]Benchmark mode:[/bold] {mode.label}")
            rpc_logs_ok = restart_llama_for_mode(paths, mode)
            mode_records: list[BenchmarkRunRecord] = []
            for run_index in range(1, runs_per_mode + 1):
                console.print(f"  run {run_index}/{runs_per_mode}")
                result = benchmark(
                    config.openai_base_url,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    temperature=temperature,
                    top_p=top_p,
                )
                record = BenchmarkRunRecord(
                    mode=mode,
                    run_index=run_index,
                    rpc_logs_ok=rpc_logs_ok,
                    result=result,
                )
                mode_records.append(record)
                run_records.append(record)
                run_file = result_dir / f"{mode.id}-run-{run_index:02d}.json"
                run_file.write_text(record.model_dump_json(indent=2), encoding="utf-8")
            summaries.append(summarize_mode_runs(mode, mode_records))
    finally:
        restore_mode = BenchmarkMode(
            id="current",
            label="current .env",
            rpc_workers=config.rpc_workers,
            tensor_split=config.tensor_split,
            n_gpu_layers=config.n_gpu_layers,
        )
        compose(paths, "up", "-d", "--force-recreate", "llama-server", env=mode_env(restore_mode), check=False)
        compose(paths, "--profile", "four-workers", "stop", "rpc-worker-3", "rpc-worker-4", check=False)

    report = BenchmarkComparisonReport(
        created_at=datetime.now(timezone.utc).isoformat(),
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        runs_per_mode=runs_per_mode,
        runs=run_records,
        summaries=summaries,
    )
    (result_dir / "summary.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report, result_dir


def parse_percent(value: object) -> Optional[float]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().removesuffix("%")
    try:
        return float(cleaned)
    except ValueError:
        return None


def service_name_from_container(name: str) -> Optional[str]:
    known = ["llama-server", "rpc-worker-1", "rpc-worker-2", "rpc-worker-3", "rpc-worker-4"]
    return next((service for service in known if service in name), None)


def docker_stats(paths: ProjectPaths) -> list[DockerStatsSample]:
    output = run(
        ["docker", "stats", "--no-stream", "--format", "{{json .}}"],
        paths,
        capture=True,
        check=False,
    )
    samples: list[DockerStatsSample] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        name = str(raw.get("Name") or raw.get("Container") or "unknown")
        samples.append(
            DockerStatsSample(
                service=service_name_from_container(name),
                name=name,
                cpu_percent=parse_percent(raw.get("CPUPerc")),
                memory_usage=raw.get("MemUsage"),
                memory_percent=parse_percent(raw.get("MemPerc")),
                raw=raw,
            )
        )
    return samples


def stress_cases(
    paths: ProjectPaths,
    *,
    model_ids: list[str],
    max_tokens_values: list[int],
    include_four_workers: bool,
) -> list[StressBenchmarkCase]:
    models = [resolve_model(model_id) for model_id in model_ids]
    for model in models:
        target = model.target_path(paths)
        if not target.is_file() or target.stat().st_size == 0:
            raise RuntimeError(f"Model is not downloaded yet: {target}")

    cases: list[StressBenchmarkCase] = []
    modes = benchmark_modes(include_four_workers=include_four_workers)
    for model in models:
        target = benchmark_model_target(model)
        for max_tokens in max_tokens_values:
            for mode in modes:
                cases.append(StressBenchmarkCase(model=target, max_tokens=max_tokens, mode=mode))
    return cases


def summarize_stress_case(case: StressBenchmarkCase, records: list[StressBenchmarkRun]) -> StressBenchmarkCaseSummary:
    warmup_results = [record.result for record in records if record.phase == "warmup"]
    warm_results = [record.result for record in records if record.phase == "warm"]
    warm_predicted_tokens = metric_stats([timing_number(result, "predicted_n") for result in warm_results])
    return StressBenchmarkCaseSummary(
        case=case,
        requested_max_tokens=case.max_tokens,
        warmup_runs=len(warmup_results),
        warm_runs=len(warm_results),
        warmup_ttft_content_seconds=metric_stats([result.ttft_content_seconds for result in warmup_results]),
        warmup_total_seconds=metric_stats([result.total_seconds for result in warmup_results]),
        warmup_predicted_per_second=metric_stats([timing_number(result, "predicted_per_second") for result in warmup_results]),
        warm_ttft_content_seconds=metric_stats([result.ttft_content_seconds for result in warm_results]),
        warm_total_seconds=metric_stats([result.total_seconds for result in warm_results]),
        warm_predicted_per_second=metric_stats([timing_number(result, "predicted_per_second") for result in warm_results]),
        warm_prompt_per_second=metric_stats([timing_number(result, "prompt_per_second") for result in warm_results]),
        warm_predicted_tokens=warm_predicted_tokens,
        early_stop=is_early_stop(warm_predicted_tokens, case.max_tokens),
    )


def run_stress_benchmark(
    paths: ProjectPaths,
    config: RuntimeConfig,
    *,
    model_ids: list[str],
    max_tokens_values: list[int],
    warm_runs_per_case: int = 5,
    warmup_runs_per_case: int = 1,
    include_four_workers: bool = False,
    prompt: str = DEFAULT_STRESS_PROMPT,
    temperature: float = 0.0,
    top_p: float = 1.0,
    timeout: int = 600,
    output_dir: Optional[Path] = None,
) -> tuple[StressBenchmarkReport, Path]:
    if warm_runs_per_case < 5:
        raise ValueError("--runs must be at least 5 for a real stress benchmark.")
    if warmup_runs_per_case < 1:
        raise ValueError("--warmup-runs must be at least 1.")

    result_dir = output_dir or default_stress_output_dir(paths)
    result_dir.mkdir(parents=True, exist_ok=True)
    cases = stress_cases(
        paths,
        model_ids=model_ids,
        max_tokens_values=max_tokens_values,
        include_four_workers=include_four_workers,
    )
    all_runs: list[StressBenchmarkRun] = []
    summaries: list[StressBenchmarkCaseSummary] = []

    try:
        for case in cases:
            console.print(
                f"[bold]Stress case:[/bold] model={case.model.id} "
                f"max_tokens={case.max_tokens} mode={case.mode.label}"
            )
            rpc_logs_ok = restart_llama_for_case(paths, case)
            case_runs: list[StressBenchmarkRun] = []
            total_runs = warmup_runs_per_case + warm_runs_per_case
            for run_index in range(1, total_runs + 1):
                phase = "warmup" if run_index <= warmup_runs_per_case else "warm"
                console.print(f"  {phase} run {run_index}/{total_runs}")
                result = benchmark(
                    config.openai_base_url,
                    prompt=prompt,
                    max_tokens=case.max_tokens,
                    timeout=timeout,
                    temperature=temperature,
                    top_p=top_p,
                )
                record = StressBenchmarkRun(
                    case=case,
                    run_index=run_index,
                    phase=phase,
                    rpc_logs_ok=rpc_logs_ok,
                    docker_stats=docker_stats(paths),
                    result=result,
                )
                all_runs.append(record)
                case_runs.append(record)
                run_file = result_dir / f"{case.id}-{phase}-run-{run_index:02d}.json"
                run_file.write_text(record.model_dump_json(indent=2), encoding="utf-8")
            summaries.append(summarize_stress_case(case, case_runs))
    finally:
        restore_mode = BenchmarkMode(
            id="current",
            label="current .env",
            rpc_workers=config.rpc_workers,
            tensor_split=config.tensor_split,
            n_gpu_layers=config.n_gpu_layers,
        )
        restore_env = mode_env_for_model(restore_mode, config.model_path)
        compose(paths, "up", "-d", "--force-recreate", "llama-server", env=restore_env, check=False)
        compose(paths, "--profile", "four-workers", "stop", "rpc-worker-3", "rpc-worker-4", check=False)

    report = StressBenchmarkReport(
        created_at=datetime.now(timezone.utc).isoformat(),
        prompt=prompt,
        model_ids=model_ids,
        max_tokens_values=max_tokens_values,
        warmup_runs_per_case=warmup_runs_per_case,
        warm_runs_per_case=warm_runs_per_case,
        temperature=temperature,
        top_p=top_p,
        include_four_workers=include_four_workers,
        llama_threads=config.llama_threads,
        rpc_threads=config.rpc_threads,
        runs=all_runs,
        summaries=summaries,
    )
    (result_dir / "summary.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report, result_dir


def seconds(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}s"


def mib(value: int) -> str:
    return f"{value / 1024 / 1024:.2f} MiB"


def print_models() -> None:
    table = Table(title="Available models")
    table.add_column("ID")
    table.add_column("File")
    table.add_column("Size")
    table.add_column("Notes")
    for model in KNOWN_MODELS:
        table.add_row(model.id, model.target_name, f"{model.size_mb} MB" if model.size_mb else "unknown", model.notes or "")
    console.print(table)


def print_gguf_report(report: GgufInspectionReport) -> None:
    summary = Table(title="GGUF inspection")
    summary.add_column("Field")
    summary.add_column("Value")
    summary.add_row("File", str(report.path))
    summary.add_row("File size", mib(report.file_bytes))
    summary.add_row("GGUF version", str(report.version))
    summary.add_row("Architecture", report.architecture or "unknown")
    summary.add_row("Block count metadata", str(report.block_count) if report.block_count is not None else "unknown")
    summary.add_row("Layer tensors found", str(report.layer_count))
    summary.add_row("Tensor count", str(report.tensor_count))
    summary.add_row("Metadata entries", str(report.metadata_count))
    summary.add_row("Alignment", str(report.alignment))
    summary.add_row("Layer bytes", mib(report.layer_bytes))
    summary.add_row("Non-layer bytes", mib(report.non_layer_bytes))
    console.print(summary)

    layers = Table(title="Layer weights")
    layers.add_column("Layer", justify="right")
    layers.add_column("Tensors", justify="right")
    layers.add_column("Bytes", justify="right")
    for layer in report.layers:
        layers.add_row(str(layer.layer_index), str(layer.tensor_count), mib(layer.bytes))
    layers.add_row("non-layer", str(report.non_layer.tensor_count), mib(report.non_layer.bytes))
    console.print(layers)

    shards = Table(title="Theoretical contiguous layer sharding")
    shards.add_column("Shard", justify="right")
    shards.add_column("Layers")
    shards.add_column("Layer count", justify="right")
    shards.add_column("Tensors", justify="right")
    shards.add_column("Bytes", justify="right")
    shards.add_column("Layer bytes %", justify="right")
    for shard in report.shard_plan:
        shards.add_row(
            str(shard.shard_index),
            f"{shard.layer_start}-{shard.layer_end}",
            str(shard.layer_count),
            str(shard.tensor_count),
            mib(shard.bytes),
            f"{shard.percent_of_layer_bytes:.1f}%",
        )
    console.print(shards)


def print_health(report: HealthReport) -> None:
    services = Table(title="Services")
    services.add_column("Service")
    services.add_column("Health")
    services.add_column("PID 1")
    for service in report.services:
        pid = "n/a" if service.pid1_alive is None else ("alive" if service.pid1_alive else "failed")
        services.add_row(service.service, service.health, pid)
    console.print(services)

    rpc = Table(title="RPC devices")
    rpc.add_column("Device")
    rpc.add_column("Endpoint")
    rpc.add_column("Found")
    for check in report.rpc_log_checks:
        rpc.add_row(check.label, check.endpoint, "yes" if check.found else "no")
    console.print(rpc)


def print_benchmark(result: BenchmarkResult) -> None:
    table = Table(title="Streaming benchmark")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("URL", result.url)
    table.add_row("Requested max_tokens", str(result.request.max_tokens))
    table.add_row("Requested temperature", str(result.request.temperature))
    table.add_row("Requested top_p", str(result.request.top_p))
    table.add_row("TTFT first chunk", seconds(result.ttft_first_chunk_seconds))
    table.add_row("TTFT content", seconds(result.ttft_content_seconds))
    table.add_row("Total time", seconds(result.total_seconds))
    table.add_row("Stream chunks", str(result.stream_chunks))
    table.add_row("Text chars", str(result.text_chars))
    table.add_row("Approx tokens/s", f"{result.approximate_tokens_per_second:.2f}")
    console.print(table)
    if result.server_timings:
        console.print(f"Server timings: {result.server_timings}")
    console.print(result.received_text.strip() or "(empty)")


def stat_cell(stats: MetricStats, *, suffix: str = "") -> str:
    if stats.median is None:
        return "n/a"
    return f"{stats.median:.3f}{suffix} [{stats.minimum:.3f}-{stats.maximum:.3f}]"


def print_benchmark_comparison(report: BenchmarkComparisonReport, result_dir: Path) -> None:
    table = Table(title="Benchmark comparison")
    table.add_column("Mode")
    table.add_column("runs")
    table.add_column("TTFT med [min-max]")
    table.add_column("Total med [min-max]")
    table.add_column("pred tok/s med [min-max]")
    table.add_column("pred_n med [min-max]")
    table.add_column("RPC logs")
    table.add_column("Note")

    for summary in report.summaries:
        mode_runs = [run for run in report.runs if run.mode.id == summary.mode.id]
        rpc_values = {run.rpc_logs_ok for run in mode_runs}
        rpc_logs = "n/a" if rpc_values == {None} else ("ok" if rpc_values == {True} else "missing")
        table.add_row(
            summary.mode.label,
            str(summary.runs),
            stat_cell(summary.ttft_content_seconds, suffix="s"),
            stat_cell(summary.total_seconds, suffix="s"),
            stat_cell(summary.predicted_per_second),
            stat_cell(summary.predicted_tokens),
            rpc_logs,
            summary.mode.note,
        )
    console.print(table)
    console.print(f"JSON results: {result_dir}")


def print_stress_report(report: StressBenchmarkReport, result_dir: Path) -> None:
    for max_tokens in report.max_tokens_values:
        table = Table(title=f"Stress benchmark max_tokens={max_tokens}")
        table.add_column("Model")
        table.add_column("Mode")
        table.add_column("requested")
        table.add_column("pred_n med [min-max]")
        table.add_column("early stop")
        table.add_column("warmup pred tok/s")
        table.add_column("warm pred tok/s med [min-max]")
        table.add_column("warm total med [min-max]")
        table.add_column("warm TTFT med [min-max]")
        table.add_column("warm runs")

        summaries = [
            summary
            for summary in report.summaries
            if summary.case.max_tokens == max_tokens
        ]
        for summary in summaries:
            table.add_row(
                summary.case.model.id,
                summary.case.mode.label,
                str(summary.requested_max_tokens),
                stat_cell(summary.warm_predicted_tokens),
                "yes" if summary.early_stop else "no",
                stat_cell(summary.warmup_predicted_per_second),
                stat_cell(summary.warm_predicted_per_second),
                stat_cell(summary.warm_total_seconds, suffix="s"),
                stat_cell(summary.warm_ttft_content_seconds, suffix="s"),
                str(summary.warm_runs),
            )
        console.print(table)

    console.print(f"JSON results: {result_dir}")
