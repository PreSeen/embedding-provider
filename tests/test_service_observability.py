from __future__ import annotations

import sys
import types
import os

import numpy as np
import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

if "torch" not in sys.modules:
    fake_torch = types.ModuleType("torch")

    class _FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    class _FakeTensor:
        pass

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def empty_cache() -> None:
            return None

        @staticmethod
        def reset_peak_memory_stats() -> None:
            return None

        @staticmethod
        def memory_allocated() -> int:
            return 0

        @staticmethod
        def max_memory_allocated() -> int:
            return 0

    fake_torch.cuda = _FakeCuda()
    fake_torch.no_grad = _FakeNoGrad
    fake_torch.device = lambda name: name
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"
    fake_torch.Tensor = _FakeTensor
    fake_torch.OutOfMemoryError = RuntimeError
    sys.modules["torch"] = fake_torch

if "transformers" not in sys.modules:
    fake_transformers = types.ModuleType("transformers")

    class _BootstrapModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def encode(self, texts: list[str], **kwargs):
            width = kwargs.get("truncate_dim") or 4
            return [[1.0] * width for _ in texts]

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return _BootstrapModel()

    class _FakeTokenizer:
        def __call__(self, text: str, **kwargs):
            return {"input_ids": text.split()}

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return _FakeTokenizer()

    fake_transformers.AutoModel = _FakeAutoModel
    fake_transformers.AutoTokenizer = _FakeAutoTokenizer
    sys.modules["transformers"] = fake_transformers

from provider.app import (
    AdaptiveBatchState,
    ContinuousBatcher,
    EmbeddingResultCache,
    InputLengthValidator,
    RequestLogBuffer,
    ProviderRuntimeStats,
    _GpuEmbedderWorker,
    _PendingItem,
    _PendingRequestState,
    _country_for_ip,
    create_app,
)
from provider.config import Settings


@dataclass
class FakeRuntime:
    reload_in_progress: bool = False
    fail_with: Exception | None = None
    estimate_max_texts_value: int = 128

    def __post_init__(self) -> None:
        self._stats = None
        self.device_name = "cpu"
        self.seen_batches: list[int] = []

    def attach_stats(self, stats: Any) -> None:
        self._stats = stats

    def runtime_status(self) -> dict[str, Any]:
        return {
            "loaded_device": "cpu",
            "preferred_device": "cpu",
            "engine_state": "hot",
            "idle_offload_enabled": False,
            "idle_offload_seconds": None,
            "idle_offload_poll_seconds": None,
            "inflight_encodes": 0,
            "idle_for_seconds": 0.0,
            "offloaded_for_seconds": None,
            "reload_in_progress": self.reload_in_progress,
            "worker_pid": None,
        }

    def encode(
        self,
        texts: list[str],
        *,
        dimensions: int | None = None,
        task: str | None = None,
        prompt_name: str | None = None,
        allow_batch_growth: bool = False,
    ) -> list[list[float]]:
        if self.fail_with is not None:
            raise self.fail_with
        self.seen_batches.append(len(texts))
        width = dimensions or 4
        return [[float(idx + 1)] * width for idx, _text in enumerate(texts)]

    def estimate_max_texts(self) -> int:
        return self.estimate_max_texts_value

    def close(self) -> None:
        return None


def _settings() -> Settings:
    return Settings(
        service_name="embedding-provider",
        model_id="jinaai/jina-embeddings-v5-text-nano",
        model_alias="jinaai/jina-embeddings-v5-text-nano",
        api_key="test-key",
        embedding_task="text-matching",
        default_dimensions=4,
        max_length=256,
        max_batch_size=8,
        normalize_embeddings=True,
        dtype="float32",
        attn_implementation=None,
        trust_remote_code=True,
        batch_window_ms=1,
        idle_offload_seconds=0,
        idle_offload_poll_seconds=0,
        device_switch_min_seconds=0,
        cpu_batch_target=8,
        cpu_to_gpu_scale_up_texts=8,
        gpu_to_cpu_scale_down_texts=2,
        gpu_to_cpu_scale_down_seconds=30,
        start_device="auto",
        cuda_visible_devices=None,
    )


def test_health_and_stats_endpoints_expose_runtime_snapshot() -> None:
    app = create_app(settings=_settings(), runtime=FakeRuntime())
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        payload = health.json()
        assert payload["ok"] is True
        assert payload["runtime"]["engine_state"] == "hot"
        assert payload["stats"]["requests_total"] == 0

        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["ready"] is True

        stats = client.get("/statsz")
        assert stats.status_code == 200
        assert stats.json()["stats"]["queue_depth"] == 0


def test_readyz_returns_503_when_runtime_is_reloading() -> None:
    app = create_app(settings=_settings(), runtime=FakeRuntime(reload_in_progress=True))
    with TestClient(app) as client:
        response = client.get("/readyz")
        assert response.status_code == 503
        assert response.json()["ready"] is False


def test_embeddings_request_echoes_request_id_and_updates_success_stats() -> None:
    app = create_app(settings=_settings(), runtime=FakeRuntime())
    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings",
            headers={
                "Authorization": "Bearer test-key",
                "X-Request-Id": "embed-req-1",
            },
            json={
                "model": "jinaai/jina-embeddings-v5-text-nano",
                "input": ["alpha", "beta"],
                "dimensions": 4,
            },
        )
        assert response.status_code == 200
        assert response.headers["X-Request-Id"] == "embed-req-1"

        stats = client.get("/statsz").json()["stats"]
        assert stats["requests_total"] == 1
        assert stats["requests_succeeded"] == 1
        assert stats["requests_failed"] == 0
        assert stats["texts_total"] == 2
        assert stats["batches_total"] == 1
        assert stats["last_request_id"] == "embed-req-1"
        assert stats["last_success_request_id"] == "embed-req-1"


@pytest.mark.parametrize(
    ("device", "expected_batches", "expected_peak"),
    [
        ("cuda", [2, 2, 2], 3),
        ("cpu", [6], 1),
    ],
)
def test_continuous_batcher_only_parallelizes_gpu_forwards(
    device: str,
    expected_batches: list[int],
    expected_peak: int,
) -> None:
    class MeasuringRuntime(FakeRuntime):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.device_name = device
            self._preferred_device = device
            self._concurrency_lock = threading.Lock()
            self._in_flight = 0
            self.peak_in_flight = 0
            self.adaptive_batch = types.SimpleNamespace(record_observed_demand=lambda **_kwargs: None)

        def effective_gpu_forward_concurrency(self) -> int:
            return 3 if self.device_name == "cuda" else 1

        def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            with self._concurrency_lock:
                self._in_flight += 1
                self.peak_in_flight = max(self.peak_in_flight, self._in_flight)
            try:
                time.sleep(0.05)
                self.seen_batches.append(len(texts))
                return [[float(text)] for text in texts]
            finally:
                with self._concurrency_lock:
                    self._in_flight -= 1

    runtime = MeasuringRuntime(estimate_max_texts_value=6)
    settings = replace(_settings(), gpu_forward_concurrency=3, max_batch_size=6)
    async def run_batch() -> list[list[float]]:
        batcher = ContinuousBatcher(runtime, ProviderRuntimeStats(), window_secs=0.001)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[list[float]]] = loop.create_future()
        state = _PendingRequestState(future=future, embeddings=[None] * 6, remaining=6)
        now = time.monotonic()
        items = [
            _PendingItem(
                text=text,
                input_index=index,
                dimensions=1,
                task=None,
                state=state,
                enqueued_at=now,
                request_id="concurrency-test",
            )
            for index, text in enumerate(["1", "2", "3", "4", "5", "6"])
        ]
        await batcher._dispatch(items, loop, observe_demand=True)
        return await future

    embeddings = asyncio.run(run_batch())
    assert sorted(runtime.seen_batches) == expected_batches
    assert runtime.peak_in_flight == expected_peak
    assert embeddings == [
        [1.0],
        [2.0],
        [3.0],
        [4.0],
        [5.0],
        [6.0],
    ]


def test_embeddings_failure_updates_error_stats_and_preserves_request_id() -> None:
    app = create_app(settings=_settings(), runtime=FakeRuntime(fail_with=ValueError("bad dims")))
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/embeddings",
            headers={
                "Authorization": "Bearer test-key",
                "X-Request-Id": "embed-req-fail",
            },
            json={
                "model": "jinaai/jina-embeddings-v5-text-nano",
                "input": ["alpha"],
            },
        )
        assert response.status_code == 400
        assert response.headers["X-Request-Id"] == "embed-req-fail"

        stats = client.get("/statsz").json()["stats"]
        assert stats["requests_total"] == 1
        assert stats["requests_succeeded"] == 0
        assert stats["requests_failed"] == 1
        assert stats["last_error_request_id"] == "embed-req-fail"
        assert "ValueError" in str(stats["last_error_summary"])


def test_input_length_validator_truncates_inputs_over_configured_token_limit_with_warning() -> None:
    validator = InputLengthValidator(_settings())
    texts = ["short input", " ".join(f"tok-{idx}" for idx in range(300))]

    truncated, warnings, counts = validator.truncate_over_limit(texts)

    assert truncated[0] == texts[0]
    assert counts[0] <= 256
    assert counts[1] > 256
    assert len(warnings) == 1
    assert warnings[0].input_index == 1
    assert warnings[0].max_length == 256
    assert warnings[0].token_count == counts[1]
    assert warnings[0].truncated_token_count <= 256
    assert "truncated" in warnings[0].message
    assert validator.token_counts([truncated[1]])[0] <= 256


def test_adaptive_batch_state_grows_conservatively_after_full_dispatches() -> None:
    state = AdaptiveBatchState(configured_max_batch_size=64)

    assert state.current_target == 1

    state.record_successful_dispatch(text_count=1, vram_cap=64, allow_growth=True)
    assert state.current_target == 2

    state.record_successful_dispatch(text_count=2, vram_cap=64, allow_growth=True)
    assert state.current_target == 4

    state.record_successful_dispatch(text_count=4, vram_cap=3, allow_growth=True)
    assert state.current_target == 4


def test_adaptive_batch_state_decays_toward_queue_demand_ema() -> None:
    state = AdaptiveBatchState(configured_max_batch_size=64, demand_ema_alpha=0.5)
    state.record_successful_dispatch(text_count=1, vram_cap=64, allow_growth=True)
    state.record_successful_dispatch(text_count=2, vram_cap=64, allow_growth=True)
    state.record_successful_dispatch(text_count=4, vram_cap=64, allow_growth=True)
    state.record_successful_dispatch(text_count=8, vram_cap=64, allow_growth=True)
    state.record_successful_dispatch(text_count=16, vram_cap=64, allow_growth=True)
    state.record_successful_dispatch(text_count=32, vram_cap=64, allow_growth=True)

    assert state.current_target == 64

    state.record_observed_demand(text_count=64)
    assert state.current_target == 64

    state.record_observed_demand(text_count=8)
    assert state.current_target == 64

    state.record_observed_demand(text_count=8)
    assert state.current_target == 32

    for _ in range(5):
        state.record_observed_demand(text_count=8)

    assert state.current_target == 8
    assert state.snapshot()["last_observed_demand"] == 8
    assert state.snapshot()["demand_ema"] is not None

    state.reset()
    assert state.current_target == 1
    assert state.snapshot()["last_batch_texts"] == 0
    assert state.snapshot()["demand_ema"] is None


def test_adaptive_batch_state_uses_backlog_ema_not_tail_chunk_size() -> None:
    state = AdaptiveBatchState(configured_max_batch_size=64, demand_ema_alpha=0.5)
    for text_count in [1, 2, 4, 8, 16, 32]:
        state.record_successful_dispatch(text_count=text_count, vram_cap=64, allow_growth=True)

    assert state.current_target == 64

    state.record_observed_demand(text_count=64)
    state.record_successful_dispatch(text_count=2, vram_cap=64, allow_growth=False)
    assert state.current_target == 64


def test_adaptive_batch_state_caps_growth_after_oom_backoff() -> None:
    state = AdaptiveBatchState(configured_max_batch_size=64)
    for text_count in [1, 2, 4, 8, 16, 32]:
        state.record_successful_dispatch(text_count=text_count, vram_cap=64, allow_growth=True)

    assert state.current_target == 64

    state.record_oom_backoff(failed_text_count=64)
    assert state.current_target == 32
    assert state.snapshot()["oom_target_ceiling"] == 32

    for _ in range(12):
        state.record_successful_dispatch(text_count=32, vram_cap=64, allow_growth=True)
        assert state.current_target == 32

    state.record_oom_backoff(failed_text_count=32)
    assert state.current_target == 16
    assert state.snapshot()["oom_target_ceiling"] == 16

    state.record_successful_dispatch(text_count=32, vram_cap=64, allow_growth=True)
    assert state.current_target == 16


def test_adaptive_batch_state_grows_past_an_oom_ceiling_after_a_while() -> None:
    state = AdaptiveBatchState(configured_max_batch_size=64, oom_ceiling_seconds=300)
    with patch("provider.app.time.monotonic", return_value=1000.0) as clock:
        state.record_oom_backoff(failed_text_count=20)
        for text_count in [1, 2, 4, 8, 10]:
            state.record_successful_dispatch(text_count=text_count, vram_cap=64, allow_growth=True)
        assert state.current_target == 10

        clock.return_value = 1299.0
        state.record_successful_dispatch(text_count=10, vram_cap=64, allow_growth=True)
        assert state.current_target == 10

        clock.return_value = 1300.0
        state.record_successful_dispatch(text_count=10, vram_cap=64, allow_growth=True)
        assert state.current_target == 20
        assert state.snapshot()["oom_target_ceiling"] is None

        # Memory is still short: the ceiling is back, and its time starts again.
        state.record_oom_backoff(failed_text_count=20)
        clock.return_value = 1599.0
        state.record_successful_dispatch(text_count=10, vram_cap=64, allow_growth=True)
        assert state.current_target == 10


def test_settings_reads_runtime_tuning_from_env() -> None:
    with patch.dict(
        os.environ,
        {
            "REQUEST_LOG_LIMIT": "1234",
            "EMBEDDING_CACHE_LIMIT": "2345",
            "DEVICE_SWITCH_MIN_SECONDS": "45",
            "CUDA_BATCH_GROWTH_FACTOR": "3",
            "CUDA_BATCH_DEMAND_EMA_ALPHA": "0.25",
            "CUDA_VRAM_SAFETY_FIXED_MB": "256",
            "CUDA_VRAM_SAFETY_TOTAL_RATIO": "0.1",
            "GPU_FORWARD_CONCURRENCY": "3",
        },
    ):
        settings = Settings.from_env()

    assert settings.request_log_limit == 1234
    assert settings.embedding_cache_limit == 2345
    assert settings.device_switch_min_seconds == 45.0
    assert settings.cuda_batch_growth_factor == 3
    assert settings.cuda_batch_demand_ema_alpha == 0.25
    assert settings.cuda_vram_safety_fixed_mb == 256
    assert settings.cuda_vram_safety_total_ratio == 0.1
    assert settings.gpu_forward_concurrency == 3


def test_gpu_forward_concurrency_defaults_to_one() -> None:
    with patch.dict(os.environ, {}, clear=True):
        settings = Settings.from_env()

    assert settings.gpu_forward_concurrency == 1


@pytest.mark.parametrize("value", ["0", "-1"])
def test_gpu_forward_concurrency_must_be_positive(value: str) -> None:
    with patch.dict(os.environ, {"GPU_FORWARD_CONCURRENCY": value}, clear=True):
        with pytest.raises(ValueError, match="GPU_FORWARD_CONCURRENCY"):
            Settings.from_env()


def test_gpu_worker_multiplexes_out_of_order_responses() -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_embedding_gpu_worker.py"
    worker = _GpuEmbedderWorker(
        replace(_settings(), gpu_forward_concurrency=2),
        command=[sys.executable, str(fixture)],
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            slow = executor.submit(worker.encode, ["slow"])
            fast = executor.submit(worker.encode, ["fast"])
            fast_result = fast.result(timeout=1)
            assert not slow.done()
            slow_result = slow.result(timeout=1)

        assert fast_result == ([[2.0]], 123.0)
        assert slow_result == ([[1.0]], 123.0)
    finally:
        worker.terminate()


def test_gpu_worker_isolates_correlated_errors() -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_embedding_gpu_worker.py"
    worker = _GpuEmbedderWorker(
        replace(_settings(), gpu_forward_concurrency=2),
        command=[sys.executable, str(fixture)],
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            failed = executor.submit(worker.encode, ["error"])
            succeeded = executor.submit(worker.encode, ["fast"])
            assert succeeded.result(timeout=1) == ([[2.0]], 123.0)
            with pytest.raises(RuntimeError, match="fake failure"):
                failed.result(timeout=1)
    finally:
        worker.terminate()


def test_gpu_worker_eof_fails_all_pending_calls_and_terminate_is_idempotent() -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_embedding_gpu_worker.py"
    worker = _GpuEmbedderWorker(
        replace(_settings(), gpu_forward_concurrency=2),
        command=[sys.executable, str(fixture)],
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        slow = executor.submit(worker.encode, ["slow"])
        exiting = executor.submit(worker.encode, ["exit"])
        with pytest.raises(RuntimeError, match="exited before responding"):
            exiting.result(timeout=1)
        with pytest.raises(RuntimeError, match="exited before responding"):
            slow.result(timeout=1)

    worker.terminate()
    worker.terminate()
    assert not worker.is_running()


def test_gpu_worker_serves_encode_requests_concurrently() -> None:
    from provider.gpu_worker import serve_requests

    lock = threading.Lock()
    forwards_in_flight = 0
    peak_in_flight = 0

    class SlowModel:
        def encode(self, texts: list[str]) -> list[list[float]]:
            nonlocal forwards_in_flight, peak_in_flight
            with lock:
                forwards_in_flight += 1
                peak_in_flight = max(peak_in_flight, forwards_in_flight)
            time.sleep(0.05)
            with lock:
                forwards_in_flight -= 1
            return [[float(len(text))] for text in texts]

    responses: list[dict[str, object]] = []
    settings = replace(_settings(), gpu_forward_concurrency=2, normalize_embeddings=False)
    requests = [
        json.dumps({"id": "one", "op": "encode", "texts": ["a"]}),
        json.dumps({"id": "two", "op": "encode", "texts": ["bb"]}),
        json.dumps({"op": "shutdown"}),
    ]

    serve_requests(
        requests,
        model=SlowModel(),
        settings=settings,
        emit=responses.append,
    )

    assert peak_in_flight == 2
    assert {response.get("id") for response in responses if response.get("id")} == {"one", "two"}


def test_request_log_buffer_keeps_recent_inputs_and_qps_buckets() -> None:
    log = RequestLogBuffer(max_inputs=3, max_requests=10)
    log.record_start(
        request_id="req-1",
        source_ip="127.0.0.1",
        source_country="localhost",
        model="model-a",
        dimensions=4,
        task="search",
        texts=["alpha", "beta"],
    )
    log.record_finish(request_id="req-1", status_code=200, duration_ms=12.34)
    log.record_start(
        request_id="req-2",
        source_ip="127.0.0.2",
        source_country="localhost",
        model="model-a",
        dimensions=4,
        task="search",
        texts=["gamma", "delta"],
    )
    log.record_finish(request_id="req-2", status_code=500, duration_ms=56.78, error_summary="boom")

    inputs = log.recent_inputs(limit=10)
    assert [item["input"] for item in inputs] == ["delta", "gamma", "beta"]
    assert inputs[0]["request_id"] == "req-2"
    assert inputs[0]["source_country"] == "localhost"

    requests = log.recent_requests(limit=10)
    assert requests[0]["status"] == "error"
    assert requests[0]["error_summary"] == "boom"
    assert requests[1]["status"] == "ok"

    buckets = log.qps_buckets(window_seconds=3600, bucket_seconds=30)
    assert sum(bucket["requests"] for bucket in buckets) == 2
    assert sum(bucket["texts"] for bucket in buckets) == 4
    assert sum(bucket["failed"] for bucket in buckets) == 1


def test_embedding_result_cache_eviction_and_snapshot() -> None:
    cache = EmbeddingResultCache(max_entries=2)
    keys = [
        ("model", 4, "task", None, "alpha"),
        ("model", 4, "task", None, "beta"),
        ("model", 4, "task", None, "gamma"),
    ]
    cache.set_many([(keys[0], [1.0]), (keys[1], [2.0])])
    assert cache.get_many([keys[0]]) == [[1.0]]

    cache.set_many([(keys[2], [3.0])])
    assert cache.get_many([keys[1], keys[2]]) == [None, [3.0]]

    snapshot = cache.snapshot()
    assert snapshot["entries"] == 2
    assert snapshot["max_entries"] == 2
    assert snapshot["hits"] == 2
    assert snapshot["misses"] == 1


def test_embedding_result_cache_stores_float32_arrays_and_returns_the_same_values() -> None:
    # A tuple of 1024 Python floats takes 32.7 KiB; a float32 array 4.3 KiB.  The provider's embeddings
    # are float32 (computed in bf16, normalised in float32), so storing float32 loses nothing.
    cache = EmbeddingResultCache(max_entries=4)
    key = ("model", 1024, "retrieval", "query", "alpha")
    embedding = (np.arange(1, 1025, dtype=np.float32) / np.float32(3.0)).tolist()
    cache.set_many([(key, embedding)])

    stored = cache._items[key]
    assert isinstance(stored, np.ndarray) and stored.dtype == np.float32
    assert cache.get_many([key]) == [embedding]


def test_country_for_ip_identifies_local_networks() -> None:
    assert _country_for_ip("127.0.0.1") == "localhost"
    assert _country_for_ip("192.168.1.10") == "LAN"
    assert _country_for_ip("not-an-ip") == "unknown"


def test_embeddings_forwards_prompt_name_and_separates_cache_by_prompt_name() -> None:
    class RecordingRuntime(FakeRuntime):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.calls: list[tuple[str | None, str | None, list[str]]] = []

        def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            self.calls.append((kwargs.get("task"), kwargs.get("prompt_name"), list(texts)))
            return [[1.0] * 4 for _ in texts]

    runtime = RecordingRuntime()
    app = create_app(settings=_settings(), runtime=runtime)
    headers = {"Authorization": "Bearer test-key"}
    with TestClient(app) as client:
        for prompt_name in ("query", "document", "query"):
            response = client.post(
                "/v1/embeddings",
                headers=headers,
                json={"input": ["alpha"], "task": "retrieval", "prompt_name": prompt_name},
            )
            assert response.status_code == 200

    # the second "query" is a cache hit; "query" and "document" never share an entry
    assert runtime.calls == [
        ("retrieval", "query", ["alpha"]),
        ("retrieval", "document", ["alpha"]),
    ]


def test_embeddings_rejects_unknown_prompt_name() -> None:
    app = create_app(settings=_settings(), runtime=FakeRuntime())
    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings",
            headers={"Authorization": "Bearer test-key"},
            json={"input": ["alpha"], "prompt_name": "passage"},
        )
    assert response.status_code == 422


def test_continuous_batcher_groups_items_by_prompt_name() -> None:
    class RecordingRuntime(FakeRuntime):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.calls: list[tuple[str | None, list[str]]] = []

        def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            self.calls.append((kwargs.get("prompt_name"), list(texts)))
            return [[1.0] for _ in texts]

    runtime = RecordingRuntime()

    async def run_batch() -> None:
        batcher = ContinuousBatcher(runtime, ProviderRuntimeStats(), window_secs=0.001)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[list[float]]] = loop.create_future()
        state = _PendingRequestState(future=future, embeddings=[None] * 3, remaining=3)
        now = time.monotonic()
        items = [
            _PendingItem(
                text=text,
                input_index=index,
                dimensions=1,
                task="retrieval",
                prompt_name=prompt_name,
                state=state,
                enqueued_at=now,
                request_id="prompt-name-test",
            )
            for index, (text, prompt_name) in enumerate([("a", "query"), ("b", "document"), ("c", "query")])
        ]
        await batcher._dispatch(items, loop, observe_demand=True)
        await future

    asyncio.run(run_batch())
    assert sorted(runtime.calls) == [("document", ["b"]), ("query", ["a", "c"])]


def test_input_length_validator_counts_query_prefix_instead_of_document_prefix() -> None:
    seen: list[str] = []

    class RecordingTokenizer:
        def __call__(self, text: str, **kwargs: Any) -> dict[str, list[str]]:
            seen.append(text)
            return {"input_ids": text.split()}

    validator = InputLengthValidator(_settings())
    validator._tokenizer = RecordingTokenizer()

    validator.token_counts(["hello"])
    validator.token_counts(["hello"], prompt_name="query")
    validator.token_counts(["hello"], prompt_name="document")

    assert seen == ["Document: hello", "Query: hello", "Document: hello"]


def test_gpu_worker_client_sends_prompt_name_to_worker_process() -> None:
    worker = _GpuEmbedderWorker(_settings())
    sent: list[dict[str, Any]] = []

    def fake_request(payload: dict[str, Any]) -> dict[str, Any]:
        sent.append(payload)
        return {"status": "ok", "embeddings": [[1.0]], "sample_bytes_per_text": None}

    worker._request = fake_request  # type: ignore[method-assign]
    worker.encode(["alpha"], task="retrieval", prompt_name="query")

    assert sent[0]["task"] == "retrieval"
    assert sent[0]["prompt_name"] == "query"


def test_gpu_worker_process_passes_prompt_name_only_when_model_accepts_it() -> None:
    from provider.gpu_worker import serve_requests

    seen: list[dict[str, Any]] = []

    class PromptModel:
        def encode(self, texts: list[str], task: str, prompt_name: str | None = "document") -> list[list[float]]:
            seen.append({"task": task, "prompt_name": prompt_name})
            return [[float(len(text))] for text in texts]

    class PlainModel:
        def encode(self, texts: list[str]) -> list[list[float]]:
            seen.append({})
            return [[float(len(text))] for text in texts]

    settings = replace(_settings(), normalize_embeddings=False)
    requests = [
        json.dumps({"id": "one", "op": "encode", "texts": ["a"], "task": "retrieval", "prompt_name": "query"}),
        json.dumps({"op": "shutdown"}),
    ]
    responses: list[dict[str, object]] = []
    serve_requests(requests, model=PromptModel(), settings=settings, emit=responses.append)
    serve_requests(requests, model=PlainModel(), settings=settings, emit=responses.append)

    assert seen == [{"task": "retrieval", "prompt_name": "query"}, {}]
    assert all(response.get("status") == "ok" for response in responses if response.get("id"))


def test_request_log_buffer_records_prompt_name() -> None:
    log = RequestLogBuffer(max_inputs=3, max_requests=3)
    log.record_start(
        request_id="req-1",
        source_ip=None,
        source_country="unknown",
        model="model-a",
        dimensions=4,
        task="retrieval",
        prompt_name="query",
        texts=["alpha"],
    )
    assert log.recent_inputs(limit=1)[0]["prompt_name"] == "query"
    assert log.recent_requests(limit=1)[0]["prompt_name"] == "query"


def test_settings_reads_interactive_max_tokens() -> None:
    with patch.dict(os.environ, {"INTERACTIVE_MAX_TOKENS": "1024"}, clear=True):
        assert Settings.from_env().interactive_max_tokens == 1024
    with patch.dict(os.environ, {}, clear=True):
        assert Settings.from_env().interactive_max_tokens == 0


def test_continuous_batcher_caps_forward_by_padded_token_budget() -> None:
    runtime = FakeRuntime()

    async def run() -> list[_PendingItem]:
        batcher = ContinuousBatcher(runtime, ProviderRuntimeStats(), window_secs=0.001, max_forward_tokens=10)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[list[float]]] = loop.create_future()
        state = _PendingRequestState(future=future, embeddings=[None] * 4, remaining=4)
        now = time.monotonic()
        items = [
            _PendingItem(
                text=f"t{index}",
                input_index=index,
                dimensions=1,
                task=None,
                state=state,
                enqueued_at=now,
                request_id="budget-test",
                token_count=token_count,
            )
            for index, token_count in enumerate([3, 3, 3, 6])
        ]
        return await batcher._dispatch(items, loop, observe_demand=True)

    overflow = asyncio.run(run())
    # 3 texts padded to 3 tokens fit the 10-token budget; adding the 6-token text pads 4 texts to 24.
    assert runtime.seen_batches == [3]
    assert [item.token_count for item in overflow] == [6]


def test_continuous_batcher_forwards_one_text_over_token_budget_alone() -> None:
    runtime = FakeRuntime()

    async def run() -> list[_PendingItem]:
        batcher = ContinuousBatcher(runtime, ProviderRuntimeStats(), window_secs=0.001, max_forward_tokens=10)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[list[float]]] = loop.create_future()
        state = _PendingRequestState(future=future, embeddings=[None] * 2, remaining=2)
        now = time.monotonic()
        items = [
            _PendingItem(
                text=f"t{index}",
                input_index=index,
                dimensions=1,
                task=None,
                state=state,
                enqueued_at=now,
                request_id="budget-test",
                token_count=token_count,
            )
            for index, token_count in enumerate([12, 2])
        ]
        return await batcher._dispatch(items, loop, observe_demand=True)

    overflow = asyncio.run(run())
    assert runtime.seen_batches == [1]
    assert [item.token_count for item in overflow] == [2]


class BlockingRuntime(FakeRuntime):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        self.started.set()
        assert self.release.wait(timeout=10)
        return super().encode(texts, **kwargs)


def test_short_request_is_served_while_bulk_forward_is_running() -> None:
    bulk = BlockingRuntime()
    interactive = FakeRuntime()
    settings = replace(_settings(), interactive_max_tokens=4)
    app = create_app(settings=settings, runtime=bulk, interactive_runtime=interactive)
    headers = {"Authorization": "Bearer test-key"}
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        # "Document: " + 9 words = 10 tokens, over the 4-token interactive budget.
        long_text = " ".join(f"w{index}" for index in range(9))
        bulk_future = pool.submit(client.post, "/v1/embeddings", headers=headers, json={"input": [long_text]})
        assert bulk.started.wait(timeout=10)

        short = client.post("/v1/embeddings", headers=headers, json={"input": ["recall query"]})

        assert short.status_code == 200
        assert interactive.seen_batches == [1]
        assert not bulk_future.done()
        bulk.release.set()
        assert bulk_future.result(timeout=10).status_code == 200
        assert bulk.seen_batches == [1]

        queue = client.get("/statsz").json()["interactive_queue"]
        assert queue["max_tokens"] == 4
        assert queue["stats"]["batches_total"] == 1
        requests = {item["queue"] for item in client.get("/request-logz").json()["requests"]}
        assert requests == {"bulk", "interactive"}


def test_interactive_encoder_is_loaded_at_startup_not_at_app_creation() -> None:
    # provider/__init__.py imports provider.app, whose module-level create_app() runs in every process
    # that imports the package, the GPU worker included. Loading the interactive CPU model there hides
    # CUDA while the model loads, so the worker's CUDA init then reported "No CUDA GPUs are available".
    class CountingRuntime(FakeRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.interactive_encoders_created = 0

        def create_interactive_encoder(self) -> FakeRuntime:
            self.interactive_encoders_created += 1
            return FakeRuntime()

    runtime = CountingRuntime()
    settings = replace(_settings(), interactive_max_tokens=4)
    app = create_app(settings=settings, runtime=runtime)

    assert runtime.interactive_encoders_created == 0
    with TestClient(app) as client:
        assert runtime.interactive_encoders_created == 1
        response = client.post(
            "/v1/embeddings", headers={"Authorization": "Bearer test-key"}, json={"input": ["recall query"]}
        )
        assert response.status_code == 200
        assert client.get("/statsz").json()["interactive_queue"]["stats"]["batches_total"] == 1


def test_requests_use_one_queue_when_interactive_budget_is_unset() -> None:
    bulk = FakeRuntime()
    app = create_app(settings=_settings(), runtime=bulk)
    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings", headers={"Authorization": "Bearer test-key"}, json={"input": ["recall query"]}
        )
        assert response.status_code == 200
        assert bulk.seen_batches == [1]
        assert client.get("/statsz").json()["interactive_queue"] is None


def test_interactive_encoder_owns_a_separate_cpu_model_instance() -> None:
    from provider.app import EmbedderRuntime

    settings = replace(_settings(), start_device="cpu", interactive_max_tokens=4)
    runtime = EmbedderRuntime(settings)
    encoder = runtime.create_interactive_encoder()

    assert encoder._model is not runtime._model
    embeddings = encoder.encode(["alpha"], dimensions=4, task="retrieval", prompt_name="query")
    assert len(embeddings) == 1
    assert embeddings[0] == pytest.approx([0.5, 0.5, 0.5, 0.5])


def _overflow_settings() -> Settings:
    return replace(
        _settings(),
        peer_base_url="http://peer.test/retrieval/v1",
        peer_api_key="peer-key",
        overflow_busy_seconds=0.05,
    )


def _peer_transport(seen: list[httpx.Request], *, status: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if status != 200:
            return httpx.Response(status, json={"detail": "peer failed"})
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"object": "embedding", "index": index, "embedding": [9.0] * body["dimensions"]}
                    for index in range(len(body["input"]))
                ],
                "model": "peer-model",
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
                "warnings": [],
            },
        )

    return httpx.MockTransport(handler)


def _hold_queue_busy(client: TestClient, pool: ThreadPoolExecutor, runtime: BlockingRuntime) -> Any:
    """Start a forward that blocks, then wait until the queue has been busy past the overflow threshold."""
    held = pool.submit(
        client.post, "/v1/embeddings", headers={"Authorization": "Bearer test-key"}, json={"input": ["held"]}
    )
    assert runtime.started.wait(timeout=10)
    time.sleep(0.15)
    return held


def test_busy_queue_sends_request_to_peer_with_resolved_task_and_overflow_header() -> None:
    local = BlockingRuntime()
    seen: list[httpx.Request] = []
    app = create_app(settings=_overflow_settings(), runtime=local, peer_transport=_peer_transport(seen))
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        held = _hold_queue_busy(client, pool, local)

        response = client.post(
            "/v1/embeddings",
            headers={"Authorization": "Bearer test-key"},
            json={"input": ["recall query"], "prompt_name": "query"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["data"][0]["embedding"] == [9.0] * 4
        assert body["usage"]["total_tokens"] == 7
        assert len(seen) == 1
        assert str(seen[0].url) == "http://peer.test/retrieval/v1/embeddings"
        assert seen[0].headers["x-gateway-overflow"] == "1"
        assert seen[0].headers["authorization"] == "Bearer peer-key"
        sent = json.loads(seen[0].content)
        # The peer's route has its own default task, so the task and dimensions are pinned from this host.
        assert sent["task"] == "text-matching"
        assert sent["dimensions"] == 4
        assert sent["prompt_name"] == "query"
        assert sent["input"] == ["recall query"]
        assert local.seen_batches == []
        assert not held.done()

        stats = client.get("/statsz").json()
        assert stats["overflow"]["forwarded_total"] == 1
        logged = {item["request_id"]: item["queue"] for item in client.get("/request-logz").json()["requests"]}
        assert "peer" in logged.values()
        local.release.set()
        assert held.result(timeout=10).status_code == 200


def test_idle_queue_serves_locally_even_with_a_peer_configured() -> None:
    local = FakeRuntime()
    seen: list[httpx.Request] = []
    app = create_app(settings=_overflow_settings(), runtime=local, peer_transport=_peer_transport(seen))
    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings", headers={"Authorization": "Bearer test-key"}, json={"input": ["recall query"]}
        )
        assert response.status_code == 200
        assert local.seen_batches == [1]
        assert seen == []
        assert client.get("/statsz").json()["overflow"]["forwarded_total"] == 0


def test_request_that_already_crossed_is_served_locally_even_when_busy() -> None:
    local = BlockingRuntime()
    seen: list[httpx.Request] = []
    app = create_app(settings=_overflow_settings(), runtime=local, peer_transport=_peer_transport(seen))
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        held = _hold_queue_busy(client, pool, local)
        threading.Timer(0.3, local.release.set).start()

        response = client.post(
            "/v1/embeddings",
            headers={"Authorization": "Bearer test-key", "x-gateway-overflow": "1"},
            json={"input": ["from the peer"]},
        )

        assert response.status_code == 200
        assert seen == []
        assert held.result(timeout=10).status_code == 200


def test_peer_failure_serves_the_request_locally() -> None:
    local = BlockingRuntime()
    seen: list[httpx.Request] = []
    app = create_app(settings=_overflow_settings(), runtime=local, peer_transport=_peer_transport(seen, status=500))
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        held = _hold_queue_busy(client, pool, local)
        threading.Timer(0.3, local.release.set).start()

        response = client.post(
            "/v1/embeddings", headers={"Authorization": "Bearer test-key"}, json={"input": ["recall query"]}
        )

        assert response.status_code == 200
        assert response.json()["data"][0]["embedding"] == [1.0] * 4
        assert len(seen) == 1
        overflow = client.get("/statsz").json()["overflow"]
        assert overflow["forwarded_total"] == 0
        assert overflow["peer_failures_total"] == 1
        assert held.result(timeout=10).status_code == 200


def test_settings_reads_overflow_and_requires_a_peer_when_enabled() -> None:
    env = {"PEER_BASE_URL": "http://peer.test/v1", "PEER_API_KEY": "k", "OVERFLOW_BUSY_SECONDS": "10", "PEER_TIMEOUT_SECONDS": "30"}
    with patch.dict(os.environ, env, clear=True):
        settings = Settings.from_env()
    assert (settings.peer_base_url, settings.peer_api_key) == ("http://peer.test/v1", "k")
    assert (settings.overflow_busy_seconds, settings.peer_timeout_seconds) == (10.0, 30.0)
    with patch.dict(os.environ, {}, clear=True):
        settings = Settings.from_env()
    assert settings.peer_base_url is None
    assert settings.overflow_busy_seconds == 0.0
    # Callers give up after 60 s (Memory writes), so the peer wait must end well before that.
    assert settings.peer_timeout_seconds == 10.0
    with patch.dict(os.environ, {"OVERFLOW_BUSY_SECONDS": "10"}, clear=True):
        with pytest.raises(ValueError, match="PEER_BASE_URL"):
            Settings.from_env()


def test_interactive_gpu_prewarms_separate_worker_and_closes_it() -> None:
    class GPU(FakeRuntime):
        closed = False

        def runtime_status(self):
            return {**super().runtime_status(), "preferred_device": "cuda", "loaded_device": self.device_name}

        def close(self):
            self.closed = True

    gpu = GPU()
    gpu.device_name = "cuda"
    bulk = FakeRuntime()
    settings = replace(_settings(), interactive_device="cuda", interactive_max_tokens=1024)
    with patch("provider.app.EmbedderRuntime", return_value=gpu) as factory:
        app = create_app(settings=settings, runtime=bulk)
        factory.assert_not_called()
        with TestClient(app) as client:
            config = factory.call_args.args[0]
            assert config.idle_offload_seconds == config.gpu_to_cpu_scale_down_texts == 0
            assert gpu.seen_batches and not bulk.seen_batches
            assert client.get("/healthz").json()["interactive_queue"]["runtime"]["loaded_device"] == "cuda"
            response = client.post(
                "/v1/embeddings", headers={"Authorization": "Bearer test-key"}, json={"input": ["recall query"]}
            )
            assert response.status_code == 200
            assert gpu.seen_batches[-1] == 1 and not bulk.seen_batches
        assert gpu.closed


def test_cuda_interactive_startup_fails_without_visible_device() -> None:
    settings = replace(_settings(), interactive_device="cuda", interactive_max_tokens=1024)
    with patch("provider.app.EmbedderRuntime", return_value=FakeRuntime()):
        with pytest.raises(RuntimeError, match="requires a visible GPU"):
            with TestClient(create_app(settings=settings, runtime=FakeRuntime())):
                pytest.fail("unexpected readiness")


def test_nvml_probes_refresh_free_bytes_without_spawning_processes() -> None:
    from provider.app import _probe_cuda_memory_bytes

    with (
        patch("provider.app._init_nvml"),
        patch("provider.app.pynvml.nvmlDeviceGetHandleByIndex", return_value="card") as handle,
        patch("provider.app.pynvml.nvmlDeviceGetMemoryInfo", side_effect=[
            types.SimpleNamespace(free=n, total=100) for n in (60, 30)
        ]),
        patch("provider.app.subprocess.run", side_effect=AssertionError("unexpected subprocess")),
    ):
        assert _probe_cuda_memory_bytes("4") == (60, 100)
        assert _probe_cuda_memory_bytes("4") == (30, 100)
        handle.assert_called_with(4)


def test_parallel_dispatch_grows_from_the_complete_batch_under_backlog() -> None:
    from provider.app import EmbedderRuntime

    class ParallelRuntime(FakeRuntime):
        _preferred_device = "cuda"
        record_parallel_dispatch = EmbedderRuntime.record_parallel_dispatch

        def effective_gpu_forward_concurrency(self) -> int:
            return 2

        def _estimate_vram_text_cap(self) -> int:
            return 4

    async def run():
        runtime = ParallelRuntime(estimate_max_texts_value=2)
        runtime.adaptive_batch = AdaptiveBatchState(configured_max_batch_size=8)
        runtime.adaptive_batch.record_successful_dispatch(text_count=1, vram_cap=4, allow_growth=True)
        batcher = ContinuousBatcher(runtime, ProviderRuntimeStats(), window_secs=0)
        loop = asyncio.get_running_loop()
        state = _PendingRequestState(future=loop.create_future(), embeddings=[None] * 3, remaining=3)
        items = [
            _PendingItem(text=str(i), input_index=i, dimensions=1, task=None, state=state,
                         enqueued_at=time.monotonic(), request_id="test")
            for i in range(3)
        ]
        overflow = await batcher._dispatch(items, loop, observe_demand=True)
        assert len(overflow) == 1
        assert runtime.seen_batches == [1, 1]
        assert runtime.adaptive_batch.current_target == 4

    asyncio.run(run())
