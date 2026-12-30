from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: str | None = None) -> int | None:
    value = os.getenv(name, default)
    if value in (None, ""):
        return None
    return int(value)


def _env_float(name: str, default: str) -> float:
    return float(os.getenv(name, default))


def _positive_env_int(name: str, default: str) -> int:
    value = int(os.getenv(name, default))
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class Settings:
    service_name: str
    model_id: str
    model_alias: str | None
    api_key: str | None
    embedding_task: str | None
    default_dimensions: int | None
    max_length: int | None
    max_batch_size: int | None
    normalize_embeddings: bool
    dtype: str
    attn_implementation: str | None
    trust_remote_code: bool
    batch_window_ms: int
    idle_offload_seconds: float
    idle_offload_poll_seconds: float
    device_switch_min_seconds: float
    cpu_batch_target: int
    cpu_to_gpu_scale_up_texts: int
    gpu_to_cpu_scale_down_texts: int
    gpu_to_cpu_scale_down_seconds: float
    start_device: str
    cuda_visible_devices: str | None
    request_log_limit: int = 100_000
    embedding_cache_limit: int = 100_000
    cuda_batch_growth_factor: int = 2
    cuda_batch_demand_ema_alpha: float = 0.75
    cuda_vram_safety_fixed_mb: int = 512
    cuda_vram_safety_total_ratio: float = 0.05
    gpu_forward_concurrency: int = 1
    cuda_retry_seconds: float = 300.0
    interactive_device: str = "cpu"
    interactive_batch_window_ms: int = 5
    interactive_max_tokens: int = 0
    cuda_max_forward_tokens: int = 0
    cpu_max_forward_tokens: int = 0
    peer_base_url: str | None = None
    peer_api_key: str | None = None
    peer_timeout_seconds: float = 10.0
    overflow_busy_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.interactive_device not in ("cpu", "cuda"):
            raise ValueError("INTERACTIVE_DEVICE must be cpu or cuda")
        if self.interactive_batch_window_ms < 0:
            raise ValueError("INTERACTIVE_BATCH_WINDOW_MS must be nonnegative")
        if self.overflow_busy_seconds > 0 and not self.peer_base_url:
            raise ValueError("OVERFLOW_BUSY_SECONDS needs PEER_BASE_URL")
        for name, budget in (
            ("CUDA_MAX_FORWARD_TOKENS", self.cuda_max_forward_tokens),
            ("CPU_MAX_FORWARD_TOKENS", self.cpu_max_forward_tokens),
        ):
            if budget and self.max_length and budget < self.max_length:
                raise ValueError(f"{name}={budget} must cover one text at MAX_LENGTH={self.max_length}")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            service_name=os.getenv("SERVICE_NAME", "embedding-provider"),
            model_id=os.getenv("MODEL_ID", "jinaai/jina-embeddings-v5-text-nano"),
            model_alias=os.getenv("MODEL_ALIAS") or None,
            api_key=os.getenv("API_KEY") or None,
            embedding_task=os.getenv("EMBEDDING_TASK") or None,
            default_dimensions=_env_int("DEFAULT_DIMENSIONS", "768"),
            max_length=_env_int("MAX_LENGTH", "8192"),
            max_batch_size=_env_int("MAX_BATCH_SIZE", "64"),
            normalize_embeddings=_env_bool("NORMALIZE_EMBEDDINGS", True),
            dtype=os.getenv("DTYPE", "bfloat16"),
            attn_implementation=os.getenv("ATTN_IMPLEMENTATION") or None,
            trust_remote_code=_env_bool("TRUST_REMOTE_CODE", True),
            batch_window_ms=_env_int("BATCH_WINDOW_MS", "200") or 200,
            idle_offload_seconds=float(os.getenv("IDLE_OFFLOAD_SECONDS", "1800")),
            idle_offload_poll_seconds=float(os.getenv("IDLE_OFFLOAD_POLL_SECONDS", "30")),
            device_switch_min_seconds=float(os.getenv("DEVICE_SWITCH_MIN_SECONDS", "30")),
            cpu_batch_target=_env_int("CPU_BATCH_TARGET", "8") or 8,
            cpu_to_gpu_scale_up_texts=_env_int("CPU_TO_GPU_SCALE_UP_TEXTS", "8") or 0,
            gpu_to_cpu_scale_down_texts=_env_int("GPU_TO_CPU_SCALE_DOWN_TEXTS", "8") or 0,
            gpu_to_cpu_scale_down_seconds=float(os.getenv("GPU_TO_CPU_SCALE_DOWN_SECONDS", "30")),
            start_device=os.getenv("START_DEVICE", "auto").strip().lower(),
            cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES") or None,
            request_log_limit=_env_int("REQUEST_LOG_LIMIT", "100000") or 100_000,
            embedding_cache_limit=_env_int("EMBEDDING_CACHE_LIMIT", "100000") or 100_000,
            cuda_batch_growth_factor=_env_int("CUDA_BATCH_GROWTH_FACTOR", "2") or 2,
            cuda_batch_demand_ema_alpha=_env_float("CUDA_BATCH_DEMAND_EMA_ALPHA", "0.75"),
            cuda_vram_safety_fixed_mb=_env_int("CUDA_VRAM_SAFETY_FIXED_MB", "512") or 512,
            cuda_vram_safety_total_ratio=_env_float("CUDA_VRAM_SAFETY_TOTAL_RATIO", "0.05"),
            gpu_forward_concurrency=_positive_env_int("GPU_FORWARD_CONCURRENCY", "1"),
            cuda_retry_seconds=_env_float("CUDA_RETRY_SECONDS", "300"),
            interactive_device=os.getenv("INTERACTIVE_DEVICE", "cpu").strip().lower(),
            interactive_batch_window_ms=_env_int("INTERACTIVE_BATCH_WINDOW_MS", "5") or 0,
            interactive_max_tokens=_env_int("INTERACTIVE_MAX_TOKENS", "0") or 0,
            cuda_max_forward_tokens=_env_int("CUDA_MAX_FORWARD_TOKENS", "0") or 0,
            cpu_max_forward_tokens=_env_int("CPU_MAX_FORWARD_TOKENS", "0") or 0,
            peer_base_url=(os.getenv("PEER_BASE_URL") or "").rstrip("/") or None,
            peer_api_key=os.getenv("PEER_API_KEY") or None,
            peer_timeout_seconds=_env_float("PEER_TIMEOUT_SECONDS", "10"),
            overflow_busy_seconds=_env_float("OVERFLOW_BUSY_SECONDS", "0"),
        )
