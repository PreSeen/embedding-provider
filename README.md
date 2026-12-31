# Embedding Provider

Standalone OpenAI-compatible embedding service for Stardust shared use.

## Purpose

- Run independently from `memory-connector`
- Host embedding models on a shared GPU server
- Reuse one service codebase for different embedder instances
- Start multiple isolated provider instances from different env files

## Control Plane Boundary

`embedding-provider` is a model-serving runtime, not a backend control plane.

- Active provider selection lives in `memory-connector` through `config/llm_profiles.json` and `targets.embedder`
- This service must not store backend graph state, dirty/re-embed state, or active profile overrides
- This service only owns model loading, batching, health/readiness, and runtime-local offload/reload behavior

## Runtime Model

The service is a thin OpenAI-compatible wrapper over one loaded embedding model. It does not carry `memory-connector` backend logic. To run multiple embedders, start multiple compose projects with different env files, ports, cache directories, and optional GPU pinning.

Use a user-writable cache path such as `./runtime-cache/<instance-name>` for host deployments. Avoid reusing Docker-created root-owned cache folders under `./data/`.

## Instance Examples

Example Jina v5 instance:

```bash
cp deployments/gpu4/jina-v5-nano.env.example deployments/gpu4/jina-v5-nano.env
docker compose --env-file deployments/gpu4/jina-v5-nano.env -p embedding-provider-jina-v5-nano up -d --build
```

Example Qwen instance:

```bash
cp deployments/gpu4/qwen3-embedding-0.6b.env.example deployments/gpu4/qwen3-embedding-0.6b.env
docker compose --env-file deployments/gpu4/qwen3-embedding-0.6b.env -p embedding-provider-qwen3-embedding-0-6b up -d --build
```

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
cp .env.example .env
set -a && source .env && set +a
uvicorn provider.app:app --host 127.0.0.1 --port 8000
```

## OpenAI-Compatible API

```bash
curl -X POST http://127.0.0.1:8000/v1/embeddings \
  -H "Authorization: Bearer change-me" \
  -H "Content-Type: application/json" \
  -H "X-Request-Id: demo-embed-001" \
  -d '{
    "model": "jinaai/jina-embeddings-v5-text-nano",
    "input": ["Alice leads Project Alpha"]
  }'
```

## Retrieval Mode (`task` + `prompt_name`)

Jina v5 models carry four LoRA adapters (`retrieval`, `text-matching`, `clustering`, `classification`) and two input prefixes. The two request fields are independent:

- `task` picks the LoRA adapter (default `EMBEDDING_TASK`, `text-matching` in the shipped env files).
- `prompt_name` picks the prefix the model puts in front of every input: `query` -> `Query: `, `document` -> `Document: `. When it is omitted the model default (`document`) applies, so existing callers keep their vectors.

For asymmetric search, embed the corpus and the queries with the same `task` and `dimensions`, and differ only in `prompt_name`:

```bash
# index side
curl -X POST http://127.0.0.1:8000/v1/embeddings -H "Authorization: Bearer change-me" \
  -H "Content-Type: application/json" \
  -d '{"input": ["Alice leads Project Alpha"], "task": "retrieval", "prompt_name": "document"}'

# query side
curl -X POST http://127.0.0.1:8000/v1/embeddings -H "Authorization: Bearer change-me" \
  -H "Content-Type: application/json" \
  -d '{"input": ["who leads Alpha?"], "task": "retrieval", "prompt_name": "query"}'
```

Notes:

- Vectors from different adapters are not comparable. Moving a corpus from `text-matching` to `retrieval` means re-embedding it; never mix adapters between the two sides.
- `prompt_name` is only passed to models whose `encode()` accepts it (Jina v5). Other models ignore it. Any value other than `query` / `document` is rejected with 422.
- The embedding cache, the batcher grouping, `MAX_LENGTH` token counting/truncation, and the request log all include `prompt_name`.

Observability endpoints:

```bash
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/readyz
curl http://127.0.0.1:8000/statsz
```

## Stardust GPU4

- Repo target: `stardust@stardust-gpu4:~/Projects/embedding-provider`
- Private bind: prefer `127.0.0.1` on the host, one port per instance
- Keep `memory-connector` pointing at the chosen provider instance through `GRAPHITI_EMBEDDER_BASE_URL`
- On the current `gpu4` host, the recommended path is the host-venv scripts under `scripts/`, because Docker GPU runtime is not configured.
- For public exposure, bind the model server to `127.0.0.1`, enforce `API_KEY`, and publish HTTPS through a Cloudflare named tunnel.

## Current Production Endpoint

- Public base URL: `https://embed.preseen.ai/v1`
- Current model: `jinaai/jina-embeddings-v5-text-small` (`deployments/gpu4/jina-v5-small.env`, not in git)
- Current service bind on `gpu4`: `0.0.0.0:7997`
- Provider settings:
  - `MAX_LENGTH=8192`
  - `MAX_BATCH_SIZE=64`
  - `CPU_BATCH_TARGET=8`
  - `START_DEVICE=cpu`
  - `DEFAULT_DIMENSIONS=1024`
  - `REQUEST_LOG_LIMIT=100000`
  - `EMBEDDING_CACHE_LIMIT=100000`
  - `INTERACTIVE_MAX_TOKENS=1024`, `CPU_MAX_FORWARD_TOKENS=8192` and `CUDA_MAX_FORWARD_TOKENS=8192`, with `CUDA_VISIBLE_DEVICES=1`, the card llm-gateway keeps a reserve on (see the two sections below)

## Idle GPU Offload

On CUDA hosts, the provider now keeps the HTTP process alive but moves the loaded model into a dedicated GPU worker subprocess. After a long idle window, that worker exits entirely so VRAM is actually released.

- `IDLE_OFFLOAD_SECONDS`: how long the service may stay idle before the GPU worker is terminated
- `IDLE_OFFLOAD_POLL_SECONDS`: how often the background monitor checks whether idle termination should run
- `DEVICE_SWITCH_MIN_SECONDS`: minimum interval between automatic CPU/CUDA device switches
- `START_DEVICE`: startup device policy, usually `cpu`, `cuda`, or `auto`
- `CPU_BATCH_TARGET`: normal CPU queue-drain batch target
- `CPU_TO_GPU_SCALE_UP_TEXTS`: queued/requested text count threshold that promotes CPU to CUDA (the GPU worker loads in the background; requests stay on CPU until it is ready)
- `GPU_TO_CPU_SCALE_DOWN_TEXTS`: sustained small CUDA batch threshold used for scale-down
- `GPU_TO_CPU_SCALE_DOWN_SECONDS`: how long small CUDA batches must persist before CPU scale-down
- `CUDA_VISIBLE_DEVICES`: the cards the GPU worker may use. With several cards (for example `0,1`) each GPU worker start probes their free VRAM with `nvidia-smi` and runs on the one with the most free memory (the first listed card on ties or failed probes); the worker process sees only that card, and the VRAM batch cap follows it. With one card nothing is probed. Use this when the LLM gateway moves its models between the cards. `/statsz` shows the card as `cuda_device_index`.
- `CUDA_RETRY_SECONDS` (default `300`): after the GPU worker fails to start (for example CUDA OOM because another service holds the VRAM) the runtime serves from CPU; after this many seconds the next batch of `CPU_TO_GPU_SCALE_UP_TEXTS` or more texts retries CUDA. A successful start ends the fallback and re-enables idle offload; a failed retry starts the wait again. `POST /admin/device` with `cuda` retries immediately. `/statsz` shows `cuda_fallback_reason` and `cuda_retry_in_seconds`.
- `REQUEST_LOG_LIMIT`: in-memory request/input log retention limit
- `EMBEDDING_CACHE_LIMIT`: in-memory exact-match embedding cache entry limit. Each entry holds a float32 array (4.3 KiB at 1,024 dimensions, so about 0.42 GB at 100,000 entries); the embeddings are float32 already, so a hit returns the same values a miss would
- `CUDA_BATCH_GROWTH_FACTOR`: multiplier used when CUDA target grows after full successful dispatches
- `CUDA_BATCH_DEMAND_EMA_ALPHA`: smoothing factor for lowering CUDA target toward recent average queue demand
- `CUDA_VRAM_SAFETY_FIXED_MB`: fixed CUDA free-VRAM safety headroom
- `CUDA_VRAM_SAFETY_TOTAL_RATIO`: proportional CUDA total-VRAM safety headroom
- `GPU_FORWARD_CONCURRENCY`: maximum simultaneous forwards inside the one CUDA worker; defaults to `1`

When idle offload is enabled:

- an unused embedding model vacates VRAM after the configured idle threshold because the GPU worker exits
- the next embedding request automatically starts a fresh GPU worker before inference
- `/healthz` exposes a `runtime` block with `loaded_device`, `engine_state`, `idle_for_seconds`, `reload_in_progress`, and `worker_pid`
- `/readyz` distinguishes “process is alive” from “service is ready to accept embedding requests”
- `/statsz` exposes request counters, queue depth, last error summary, and reload/offload counters

This only affects the embedding-provider process itself. It does not touch the OCR service, system CUDA, or other GPU workloads on the host.

## Interactive Queue

`INTERACTIVE_MAX_TOKENS` (default `0`, off) splits requests into two queues by size. A request whose uncached inputs total at most that many tokens (prompt prefix included, after `MAX_LENGTH` truncation) goes to the interactive queue; everything else goes to the bulk queue. The rule needs nothing from the caller.

The interactive queue has its own model instance and its own batcher, so its forwards run beside the bulk queue's instead of after them. Without it, every request waited for the bulk forward in progress: on gpu4 a CPU forward of 8 long documents took 59–116 s, and a 1-text recall query spent about 125 s queued for a 4.4 s forward (2026-11-17). The second instance is required, not an optimisation: Jina v5 `encode()` calls `set_adapter([task])` on the model, so two concurrent forwards on one instance with different tasks would race on the active adapter. It costs one more copy of the weights in RAM (about 1.4 GB for `jina-v5-small`).

Each interactive forward is also capped at `INTERACTIVE_MAX_TOKENS` padded tokens (texts × the longest text), so a burst of short requests cannot build a long forward. The interactive queue defaults to CPU. Set `INTERACTIVE_DEVICE=cuda` to start a dedicated worker, warm it before accepting traffic and exclude it from idle offload and low-demand scale-down. Startup fails if the warmup cannot run on CUDA. Allow room for this additional model alongside the bulk model and other GPU tenants. Install the updated project dependencies including `nvidia-ml-py` and expose NVML in the runtime. VRAM probes now read live driver counters in process.

`INTERACTIVE_BATCH_WINDOW_MS` defaults to 5 ms and accepts zero. The bulk window still uses `BATCH_WINDOW_MS`. Both queues count waiting time from enqueue and immediately dispatch queued batches. The existing padded token and VRAM limits still apply. Start with `GPU_FORWARD_CONCURRENCY=1` for short Jina requests and check `interactive_queue.runtime.loaded_device` on startup.

`/statsz` and `/healthz` report it under `interactive_queue`, and `/request-logz` records each request's `queue` (`interactive`, `bulk` or `cache`).

On gpu4 the setting is `1024`. It covers 99% of memory.preseen.ai's 1-text requests (p90 514 tokens, p99 940) and 96% of its multi-text ones, while CoSens and email-classifier documents (2,400–8,192 tokens per text) stay in the bulk queue. A 1024-token forward takes about 1 s on CPU alone and 1.6 s beside a bulk forward on 8 cores. Measurements: `docs/benchmarks/2026-11-17-interactive-queue-and-cuda-peak.md`.

## Overflow to a Peer Host

`PEER_BASE_URL` and `OVERFLOW_BUSY_SECONDS` (both unset by default, off) send work to the same model on another host when this one is backed up. It follows llm-gateway's cross-region overflow: the busy host hands requests over, the peer never hands them back.

- A request is forwarded when the queue it would use (interactive or bulk) has had an unfinished text for at least `OVERFLOW_BUSY_SECONDS`. The age counts the forward in progress, so one 100 s CPU forward trips it after the threshold, and a GPU forward of about a second never does. A request whose texts are all cached is served locally; one with any uncached text is forwarded whole.
- The forward is `POST {PEER_BASE_URL}/embeddings` with `x-gateway-overflow: 1` and, if `PEER_API_KEY` is set, a bearer token. `task` and `dimensions` are sent already resolved from this host's defaults, because the peer's route has its own default task. `prompt_name` is passed through, and `model` is left out so the peer uses the model it has loaded.
- A request that carries `x-gateway-overflow` is always served locally, so two hosts that list each other cannot bounce a request.
- If the peer is unreachable, answers non-200, times out (`PEER_TIMEOUT_SECONDS`, default `10`; a stuck peer must not hold a request past the callers' own timeouts, which are 60 s for Memory writes) or returns the wrong number of vectors, the request is served locally and `peer_failures_total` is counted.
- `OVERFLOW_BUSY_SECONDS` without `PEER_BASE_URL` fails at startup.
- `/statsz` shows `overflow` (`forwarded_total`, `peer_failures_total`); `/request-logz` records forwarded requests with `queue` = `peer`.

Vectors from the peer must match this host's, so the peer has to run the same model. Measured 2026-11-18, same input on gpu4 and on the A100's `/retrieval/v1`: cosine 0.99994 for `text-matching` and 0.99992 for `retrieval` + `query` (bfloat16 CPU vs GPU). The profile name and `base_url` in memory-connector's vector stamp are unchanged, because the handover happens behind `embed.preseen.ai`.

On gpu4: `PEER_BASE_URL=http://27.221.10.54:41006/retrieval/v1` (the A100 the CN deployment uses, no auth) and `OVERFLOW_BUSY_SECONDS=10`. A CPU forward of 8 long documents takes 59–116 s and memory-connector's timeout is 120 s, so waiting longer than 10 s on a busy CPU already risks a timeout.

## CUDA Forward Token Budget

`CUDA_MAX_FORWARD_TOKENS` (default `0`, off) caps each GPU forward at that many padded tokens. It must be at least `MAX_LENGTH`, so one text at the limit always fits. The worker's VRAM peak grows about 1.3 GiB per 8192 tokens in a forward, so the cap is what bounds the worker's footprint. llm-gateway's `GPU_NEIGHBOUR_RESERVE_MIB` is sized from that footprint; the two must be changed together. Measured on an RTX 5090 at `MAX_LENGTH=8192` (process footprint as `nvidia-smi` reports it): 1.92 GiB loaded, 3.36 GiB at 8,192 tokens, 4.73 at 16,384, 7.86 at 32,768, 14.1 at 65,536. A cap of 8192 loses almost no throughput: a forward costs about 0.2 s per 8192-token text from batch 2 upward.

`CPU_MAX_FORWARD_TOKENS` (default `0`, off) does the same for CPU forwards, and must also be at least `MAX_LENGTH`. On CPU the process RSS grows about 1.25 GB per 8192-token text in a forward (measured 2026-11-20 on gpu4: 1.96 GB loaded, 4.68 GB with one 8192-token text, 5.92 GB with two). Without the cap one bulk forward of 8 such texts took the process to 15 GB and pushed the box into swap. CPU time grows with the tokens, not with the number of forwards (one 8192-token text 21 s, two 42 s), so the cap costs no throughput.

## GPU Forward Concurrency

The bulk queue's CPU inference always stays serial because parallel CPU forwards compete for the same cores without improving useful throughput (the interactive queue above is a separate, short forward). CUDA can use bounded concurrent forwards when `GPU_FORWARD_CONCURRENCY` is greater than `1`: the central batcher splits only the current adaptive text budget across lanes, the parent correlates out-of-order worker responses by request ID, and the child retains one model copy. `/statsz` reports `gpu_forward_concurrency_configured`, `gpu_forward_concurrency_effective`, `gpu_forwards_in_flight`, and `gpu_forward_peak_in_flight`.

Keep the generic default at `1`. Benchmark `jina-v5-small` candidates in an isolated local instance before changing its production env:

```bash
.venv/bin/python scripts/benchmark_gpu_forward_concurrency.py \
  --env-file deployments/gpu4/jina-v5-small.env \
  --candidates 1,2,4 \
  --output docs/benchmarks/jina-v5-small-gpu-forward-concurrency.md
```

The benchmark never prints the API key and requires at least 10% aggregate throughput improvement, no workload P95 regression above 10%, no errors/OOM, safe VRAM, and successful worker offload.

## VRAM-Aware Batching

On CUDA hosts, `MAX_BATCH_SIZE` is a hard upper bound, not the batch size used blindly. Before the runtime has a GPU memory sample, it probes with a single text. The GPU worker reports peak memory growth per text for that real encode call, and later chunks use the current free VRAM minus safety headroom to choose the next batch size. Batch growth is ramped after the probe, so the runtime grows at most 1, 2, 4, 8, and onward instead of jumping directly to the hard cap. The CUDA target stays stable across small follow-up requests; sustained small batches are handled by scaling back down to CPU. If available VRAM is below the safety headroom, the runtime keeps forwarding one text at a time. CUDA OOM backoff remains the final guard for unusually large inputs: it halves the batch and keeps that as a ceiling for `CUDA_RETRY_SECONDS` (default 300), after which the batch may grow again. On CPU, `CPU_BATCH_TARGET` controls the normal queue-drain target, with `MAX_BATCH_SIZE` still acting as the hard upper bound.

## A100 (CN)

Two instances serve CN Memory: cards 4 (port 17997) and 7 (port 17996), behind the proxy on ports 18120 and 18101 (public `http://27.221.10.54:41006/retrieval/v1`). Everything the host runs comes from `deployments/a100`; do not edit it there.

```bash
scripts/deploy_a100.sh            # origin/main
scripts/deploy_a100.sh <commit>   # an earlier commit of main that has deployments/a100, to go back
```

It unpacks the commit to `/opt/embedding-provider/<commit>`, writes the three systemd units, and restarts one instance after the other, so one of them always answers. The proxy restarts only when its rules changed; its ports are then closed for about a second. Keep the releases on the host while the proxy unit names them.

- `PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.15` lets each worker process take 6 GiB. An instance has two, bulk and interactive. Card 4 is shared with speech services, so check its free memory before raising it. It must leave room for a forward of `CUDA_MAX_FORWARD_TOKENS` (3.4 GiB at 8,192): on 2026-12-31 the former 2.75 GiB ran out of memory and held the bulk queue at 10 texts.
- One free card handled 130-140 texts/s with synthetic Chinese texts of about 200 characters (2026-12-31, 8 requests of 32 at the same time), against about 70 for the instance on card 4 before this change. A client that sends one request at a time gets much less.

## Remote Sync

```bash
bash scripts/deploy_gpu4.sh
```

This syncs the repo to `stardust-gpu4` without forcing one fixed instance to start.

To start an instance on the server:

```bash
ssh stardust-gpu4-stardust
cd ~/Projects/embedding-provider
./scripts/start_host_instance.sh deployments/gpu4/jina-v5-nano.env
```

To expose that instance on the public internet with a fixed hostname on a NATed host like `gpu4`:

```bash
./scripts/start_public_cloudflared.sh deployments/gpu4/jina-v5-nano.env
```

Set these values in `deployments/gpu4/jina-v5-nano.env` before starting the tunnel:

```bash
BIND_HOST=127.0.0.1
API_KEY=change-me
PUBLIC_UPSTREAM=127.0.0.1:7997
```

Create the named tunnel and DNS route from a machine already logged into Cloudflare:

```bash
cloudflared tunnel create embedding-provider-preseen-ai
cloudflared tunnel route dns embedding-provider-preseen-ai embed.preseen.ai
cloudflared tunnel token embedding-provider-preseen-ai
```

Run the token on `gpu4`:

```bash
docker rm -f embedding-provider-cloudflared >/dev/null 2>&1 || true
docker run -d \
  --name embedding-provider-cloudflared \
  --restart unless-stopped \
  --network host \
  cloudflare/cloudflared:latest \
  tunnel --no-autoupdate run --token <TOKEN> --url http://127.0.0.1:7997
```

Operational checks:

```bash
curl https://embed.preseen.ai/healthz
curl https://embed.preseen.ai/readyz
curl https://embed.preseen.ai/statsz
curl -H "Authorization: Bearer <API_KEY>" https://embed.preseen.ai/v1/models
docker logs --tail 50 embedding-provider-cloudflared
```

If you have a directly routable public IP and want a host-local reverse proxy instead of Cloudflare Tunnel, the repo also includes `./scripts/start_public_caddy.sh` plus `deployments/gpu4/public.Caddyfile`.

The host scripts will auto-create `deployments/.../*.env` from the matching
`.env.example` on first run. To inspect or stop one instance:

```bash
./scripts/status_host_instance.sh deployments/gpu4/jina-v5-nano.env
./scripts/stop_host_instance.sh deployments/gpu4/jina-v5-nano.env
```
