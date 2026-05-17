from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class ProjectPaths(BaseModel):
    root: Path

    @property
    def env_file(self) -> Path:
        return self.root / ".env"

    @property
    def env_example_file(self) -> Path:
        return self.root / ".env.example"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"


class RpcEndpoint(BaseModel):
    host: str
    port: int = 50052

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"

    @classmethod
    def from_address(cls, value: str) -> "RpcEndpoint":
        host, separator, port = value.strip().partition(":")
        if not host:
            raise ValueError("RPC endpoint host cannot be empty")
        return cls(host=host, port=int(port) if separator else 50052)


class RuntimeConfig(BaseModel):
    model_path: str = "/models/model.gguf"
    rpc_workers: list[RpcEndpoint] = Field(
        default_factory=lambda: [
            RpcEndpoint(host="rpc-worker-1"),
            RpcEndpoint(host="rpc-worker-2"),
        ]
    )
    tensor_split: Optional[str] = "1,1,1"
    n_gpu_layers: int = 999
    ctx_size: int = 2048
    parallel: int = 1
    llama_threads: int = 4
    rpc_threads: int = 4
    llama_cpp_ref: str = "0253fb21f595246f54c192fe8332f34173be251b"
    llama_build_jobs: int = 2
    openai_base_url: str = "http://localhost:8080"

    @field_validator("rpc_workers", mode="before")
    @classmethod
    def parse_rpc_workers(cls, value: Any) -> Union[list[RpcEndpoint], Any]:
        if isinstance(value, str):
            return [RpcEndpoint.from_address(item) for item in value.split(",") if item.strip()]
        return value

    @field_validator("tensor_split", mode="before")
    @classmethod
    def parse_empty_tensor_split(cls, value: Any) -> Union[str, None, Any]:
        return None if value == "" else value

    @property
    def rpc_workers_string(self) -> str:
        return ",".join(worker.address for worker in self.rpc_workers)

    def host_model_path(self, paths: ProjectPaths) -> Path:
        if self.model_path.startswith("/models/"):
            return paths.models_dir / self.model_path.removeprefix("/models/")
        return Path(self.model_path)


class DownloadableModel(BaseModel):
    id: str
    display_name: str
    repo: str
    filename: str
    url: HttpUrl
    target_name: str
    aliases: list[str] = Field(default_factory=list)
    sha256: Optional[str] = None
    size_mb: Optional[int] = None
    notes: Optional[str] = None

    def target_path(self, paths: ProjectPaths) -> Path:
        return paths.models_dir / self.target_name


class DownloadResult(BaseModel):
    model: DownloadableModel
    target: Path
    downloaded: bool
    verified: Optional[bool] = None
    sha256: Optional[str] = None
    bytes_written: int = 0


class GgufTensorInfo(BaseModel):
    name: str
    dimensions: list[int]
    ggml_type: int
    ggml_type_name: str
    offset: int
    bytes: int
    layer_index: Optional[int] = None

    @property
    def mib(self) -> float:
        return self.bytes / 1024 / 1024


class GgufLayerStats(BaseModel):
    layer_index: Optional[int] = None
    label: str
    tensor_count: int
    bytes: int

    @property
    def mib(self) -> float:
        return self.bytes / 1024 / 1024


class GgufShardPlanItem(BaseModel):
    shard_index: int
    layer_start: int
    layer_end: int
    layer_count: int
    tensor_count: int
    bytes: int
    percent_of_layer_bytes: float

    @property
    def mib(self) -> float:
        return self.bytes / 1024 / 1024


class GgufInspectionReport(BaseModel):
    path: Path
    file_bytes: int
    version: int
    architecture: Optional[str]
    block_count: Optional[int]
    alignment: int
    metadata_count: int
    tensor_count: int
    layer_count: int
    layer_bytes: int
    non_layer_bytes: int
    layers: list[GgufLayerStats]
    non_layer: GgufLayerStats
    shard_plan: list[GgufShardPlanItem]
    tensors: list[GgufTensorInfo]


class ServiceHealth(BaseModel):
    service: str
    container_id: Optional[str] = None
    health: str = "missing"
    healthy: bool = False
    pid1_alive: Optional[bool] = None


class RpcLogCheck(BaseModel):
    label: Union[Literal["RPC0", "RPC1", "RPC2", "RPC3"], str]
    endpoint: str
    found: bool


class HealthReport(BaseModel):
    services: list[ServiceHealth]
    rpc_log_checks: list[RpcLogCheck]
    ok: bool


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "local"
    messages: list[ChatMessage]
    stream: bool = True
    max_tokens: int = 64
    temperature: Optional[float] = 0.1
    top_p: Optional[float] = 1.0


class ChatDelta(BaseModel):
    model_config = ConfigDict(extra="allow")

    content: Optional[str] = None


class ChatChoice(BaseModel):
    model_config = ConfigDict(extra="allow")

    delta: ChatDelta = Field(default_factory=ChatDelta)
    finish_reason: Optional[str] = None


class ChatStreamEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    choices: list[ChatChoice] = Field(default_factory=list)
    timings: Optional[dict[str, Any]] = None


class StreamResult(BaseModel):
    url: str
    text: str
    stream_chunks: int
    text_chars: int
    total_seconds: float
    ttft_first_chunk_seconds: Optional[float] = None
    ttft_content_seconds: Optional[float] = None
    server_timings: Optional[dict[str, Any]] = None


class BenchmarkResult(BaseModel):
    request: ChatCompletionRequest
    url: str
    prompt: str
    ttft_first_chunk_seconds: Optional[float]
    ttft_content_seconds: Optional[float]
    total_seconds: float
    stream_chunks: int
    text_chars: int
    approximate_tokens: int
    approximate_tokens_per_second: float
    server_timings: Optional[dict[str, Any]]
    received_text: str


class BenchmarkMode(BaseModel):
    id: str
    label: str
    rpc_workers: list[RpcEndpoint] = Field(default_factory=list)
    tensor_split: Optional[str] = None
    n_gpu_layers: int = 0
    note: str = ""

    @property
    def rpc_workers_string(self) -> str:
        return ",".join(worker.address for worker in self.rpc_workers)


class BenchmarkRunRecord(BaseModel):
    mode: BenchmarkMode
    run_index: int
    rpc_logs_ok: Optional[bool] = None
    result: BenchmarkResult


class MetricStats(BaseModel):
    median: Optional[float] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None


class BenchmarkModeSummary(BaseModel):
    mode: BenchmarkMode
    runs: int
    ttft_content_seconds: MetricStats
    total_seconds: MetricStats
    predicted_per_second: MetricStats
    prompt_per_second: MetricStats
    predicted_tokens: MetricStats


class BenchmarkComparisonReport(BaseModel):
    created_at: str
    prompt: str
    max_tokens: int
    temperature: float
    top_p: float
    runs_per_mode: int
    runs: list[BenchmarkRunRecord]
    summaries: list[BenchmarkModeSummary]


class BenchmarkModelTarget(BaseModel):
    id: str
    display_name: str
    model_path: str


class DockerStatsSample(BaseModel):
    service: Optional[str] = None
    name: str
    cpu_percent: Optional[float] = None
    memory_usage: Optional[str] = None
    memory_percent: Optional[float] = None
    raw: dict[str, Any] = Field(default_factory=dict)


class StressBenchmarkCase(BaseModel):
    model: BenchmarkModelTarget
    max_tokens: int
    mode: BenchmarkMode

    @property
    def id(self) -> str:
        return f"{self.model.id}-{self.max_tokens}-{self.mode.id}"


class StressBenchmarkRun(BaseModel):
    case: StressBenchmarkCase
    run_index: int
    phase: Literal["warmup", "warm"]
    rpc_logs_ok: Optional[bool] = None
    docker_stats: list[DockerStatsSample] = Field(default_factory=list)
    result: BenchmarkResult


class StressBenchmarkCaseSummary(BaseModel):
    case: StressBenchmarkCase
    requested_max_tokens: int
    warmup_runs: int
    warm_runs: int
    warmup_ttft_content_seconds: MetricStats
    warmup_total_seconds: MetricStats
    warmup_predicted_per_second: MetricStats
    warm_ttft_content_seconds: MetricStats
    warm_total_seconds: MetricStats
    warm_predicted_per_second: MetricStats
    warm_prompt_per_second: MetricStats
    warm_predicted_tokens: MetricStats
    early_stop: bool = False


class StressBenchmarkReport(BaseModel):
    created_at: str
    prompt: str
    model_ids: list[str]
    max_tokens_values: list[int]
    warmup_runs_per_case: int
    warm_runs_per_case: int
    temperature: float
    top_p: float
    include_four_workers: bool
    llama_threads: int
    rpc_threads: int
    runs: list[StressBenchmarkRun]
    summaries: list[StressBenchmarkCaseSummary]
