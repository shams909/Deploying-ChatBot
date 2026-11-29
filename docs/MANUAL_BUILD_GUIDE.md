# LabAI: Complete A-to-Z Manual Build & Debugging Handbook

This guide walks through building the **entire 2-node LabAI cluster completely by hand**—with **zero helper scripts**—from two fresh Ubuntu machines all the way to public HTTPS deployment, unit testing, and real-world debugging.

> **Target Hardware:**
> - **`node01` (`192.168.9.136`, Master + Daily/Vision LLM + Docker Control Plane):** Intel i7-12700 (P-cores `0,2,4,6,8,10,12,14`, E-cores `16-19`), `~14.88 GiB` RAM
> - **`node02` (`192.168.9.135`, Worker Pro/RP LLM):** Intel i7-12700, `~14 GiB` RAM

---

## Phase 0: OS Prep, Kernel Tuning & Core Verification (Both Nodes)

Run these commands manually on **both `node01` and `node02`**:

```bash
# 1. Inspect CPU P-core vs E-core layout (verify physical cores vs E-cores)
lscpu -e

# 2. Update OS & install C++ build toolchain + curl
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
  git cmake build-essential pkg-config libcurl4-openssl-dev curl ca-certificates

# 3. Minimize swap aggressiveness so model weights stay in RAM
echo "vm.swappiness=1" | sudo tee /etc/sysctl.d/99-labai.conf
sudo sysctl --system

# 4. Create model storage directory
sudo mkdir -p /opt/labai/models
sudo chown -R "$USER:$USER" /opt/labai
```

---

## Phase 1: Compile `llama.cpp` From Source (Both Nodes)

We compile natively (`-DGGML_NATIVE=ON`) so `llama-server` uses AVX2/FMA instructions specific to your Intel CPU:

```bash
sudo mkdir -p /opt/llama.cpp
sudo chown -R "$USER:$USER" /opt/llama.cpp
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp

cmake -S /opt/llama.cpp -B /opt/llama.cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DGGML_CURL=ON

cmake --build /opt/llama.cpp/build --config Release --target llama-server -j "$(nproc)"

# Verify binary works
/opt/llama.cpp/build/bin/llama-server --version
```

---

## Phase 2: Download Models & Create `systemd` Units Manually

### A. On `node01` (`:8082` — Solo `Gemma-3-4B-IT-Abliterated` + Vision)

1. **Download the 4-bit GGUF + Vision projector (`mmproj`):**
```bash
curl -fL --retry 5 -C - -o /opt/labai/models/tier2-reasoning.gguf \
  "https://huggingface.co/mradermacher/gemma-3-4b-it-abliterated-GGUF/resolve/main/gemma-3-4b-it-abliterated.Q4_K_M.gguf"

curl -fL --retry 5 -C - -o /opt/labai/models/tier2-mmproj.gguf \
  "https://huggingface.co/mradermacher/gemma-3-4b-it-abliterated-GGUF/resolve/main/gemma-3-4b-it-abliterated.mmproj-Q8_0.gguf"
```

2. **Hand-write `/etc/systemd/system/llama-tier2.service`:**
   - `CPUAffinity=0 2 4 6 8 10 12 14` pins inference to the 8 physical P-cores (1 thread per core).
   - `--ctx-size 12288 --parallel 3` gives `3` concurrent `4096`-token slots.
   - `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --cache-reuse 256` cuts KV RAM in half and keeps the system prompt KV prefix warm.

```bash
sudo tee /etc/systemd/system/llama-tier2.service > /dev/null <<'EOF'
[Unit]
Description=LabAI Node01 Daily + Vision Inference (Gemma-3-4B-IT-Abliterated)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=cluster
Group=cluster
CPUAffinity=0 2 4 6 8 10 12 14
Nice=-5
ExecStart=/opt/llama.cpp/build/bin/llama-server \
  --model /opt/labai/models/tier2-reasoning.gguf \
  --mmproj /opt/labai/models/tier2-mmproj.gguf \
  --alias labai-reasoning \
  --host 0.0.0.0 \
  --port 8082 \
  --threads 8 \
  --threads-batch 8 \
  --ctx-size 12288 \
  --parallel 3 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --cache-reuse 256 \
  --jinja \
  --metrics
Restart=always
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now llama-tier2
curl -s http://127.0.0.1:8082/health && echo ""
```

### B. On `node02` (`:8083` — `Qwen3.5-9B` or `L3-8B-Stheno-v3.2` + Node Exporter)

1. **Install & pin `prometheus-node-exporter` to E-cores (`16-19`):**
```bash
sudo apt-get install -y prometheus-node-exporter
sudo mkdir -p /etc/systemd/system/prometheus-node-exporter.service.d
sudo tee /etc/systemd/system/prometheus-node-exporter.service.d/override.conf > /dev/null <<'EOF'
[Service]
CPUAffinity=16 17 18 19
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now prometheus-node-exporter
```

2. **Download models (`Qwen3.5-9B` for Pro/Coding/Vision, `Stheno-8B` for RP):**
```bash
# Option 1: L3-8B-Stheno-v3.2 (RP / AI-GF, ~4.9 GB)
curl -fL --retry 5 -C - -o /opt/labai/models/stheno-8b.gguf \
  "https://huggingface.co/bartowski/L3-8B-Stheno-v3.2-GGUF/resolve/main/L3-8B-Stheno-v3.2-Q4_K_M.gguf"

# Option 2: Huihui-Qwen3.5-9B-abliterated (+mmproj) placed at:
#   /opt/labai/models/tier3-pro.gguf
#   /opt/labai/models/tier3-mmproj.gguf
```

3. **Hand-write `/etc/systemd/system/llama-tier3.service`:**
```bash
sudo tee /etc/systemd/system/llama-tier3.service > /dev/null <<'EOF'
[Unit]
Description=LabAI Tier 3 Worker Inference
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=cluster
Group=cluster
CPUAffinity=0 2 4 6 8 10 12 14
Nice=-5
ExecStart=/opt/llama.cpp/build/bin/llama-server \
  --model /opt/labai/models/stheno-8b.gguf \
  --alias labai-pro \
  --host 0.0.0.0 \
  --port 8083 \
  --threads 8 \
  --threads-batch 8 \
  --ctx-size 8192 \
  --parallel 1 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --cache-reuse 256 \
  --jinja \
  --metrics
Restart=always
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now llama-tier3
curl -s http://127.0.0.1:8083/health && echo ""
```
*(If using `tier3-pro.gguf` Qwen3.5-9B instead of Stheno, change `--model` to `/opt/labai/models/tier3-pro.gguf` and add `--mmproj /opt/labai/models/tier3-mmproj.gguf`.)*

---

## Phase 3: Initializing the Repo & Building `labai-gateway` From Scratch

### A. Initialize the Repository & Folder Tree
```bash
mkdir -p ~/Deploying-ChatBot/{gateway/app,gateway/tests,deploy/searxng,deploy/grafana/provisioning,systemd,docs}
cd ~/Deploying-ChatBot
git init
touch gateway/app/__init__.py
```

### B. Create `gateway/requirements.txt`, `gateway/pytest.ini` & `gateway/Dockerfile`

1. **`gateway/requirements.txt`**:
```text
fastapi==0.115.6
uvicorn[standard]==0.34.0
httpx==0.28.1
redis==5.2.1
pydantic==2.10.4
pydantic-settings==2.7.1
prometheus-client==0.21.1
numpy==2.2.1
fastembed==0.5.1
pytest==8.3.4
```

2. **`gateway/pytest.ini`**:
```ini
[pytest]
pythonpath = .
testpaths = tests
```

3. **`gateway/Dockerfile`**:
```dockerfile
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.fastembed_cache

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY tests/ ./tests/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
```

### C. Python Control Plane Modules (`gateway/app/`)

Instead of pointing OpenWebUI directly at `llama-server`, we built the FastAPI control plane in `gateway/app/`:

1. **`gateway/app/config.py`**: Loads all `LABAI_*` environment variables via `pydantic-settings`:
   - `tier1_url` & `tier2_url` → `node01:8082`, `tier3_url` → `node02:8083`
   - `tier1_supports_thinking=False`, `tier2_supports_thinking=False`, `tier3_supports_thinking=True`
   - `node1_max_concurrent=3`, `node2_queue_limit=2`, `circuit_breaker_failures=3`
2. **`gateway/app/backends.py`**:
   - Holds `asyncio.Semaphore(settings.node1_max_concurrent)` (`3` slots) for `node01`
   - Polls `/health` every `5s` (`poll_health_once`) and trips a 30s circuit breaker if `node02` fails 3 consecutive requests.
3. **`gateway/app/router.py`**:
   - Defines `PUBLIC_MODELS` (9 models) and `MODE_CONFIGS` (`labai-seductive`, `labai-unhinged`, `labai-conspiracy`, `labai-therapist`, `labai-strategist`).
   - **3-Stage Routing (`route_request`)**: combines regex/length heuristics (`compute_heuristic_complexity`) + local ONNX embeddings (`SemanticScorer` with `BAAI/bge-small-en-v1.5`) + live `node02` health/queue checks.
   - **Prompt Isolation**: `PRO_SYSTEM_PROMPT` + `is_conversational=False` when `requested_model == "labai-pro"` so Pro never bleeds into girlfriend roleplay; `BASE_SYSTEM_PROMPT` for `labai-auto`.
   - **Strict Context Trimming (`trim_messages_for_ctx` + `_truncate_message_content`)**: keeps `node01` payloads `<= 9500` chars (fitting inside 4096-token slots even for dense code) and `node02` `<= 24000` chars.
   - **Tokenizer-Safe Repetition (`resolve_repetition_params`)**: `frequency_penalty=0.0`, `repeat_penalty=1.04–1.05` so Gemma 3's SentencePiece tokenizer never merges `"I am"` → `"Iam"`.
4. **`gateway/app/cache.py` & `gateway/app/memory.py`**:
   - Redis exact SHA-256 cache + cosine-similarity semantic cache (`0.88` threshold).
   - Cross-chat memory extraction/recall (`labai:memory:<user_id>`), `persona`, `temp` mode, and sliding per-user token quotas (`labai:quota:<user_id>`).
5. **`gateway/app/web_search.py`**:
   - Intent detection (`_WEB_INTENT_PATTERN`, `_IMAGE_INTENT_PATTERN`), SearXNG JSON search, image URL verification, and SSRF-guarded HTML extraction.
6. **`gateway/app/main.py`**:
   - `/v1/chat/completions` SSE streaming + non-streaming handler.
   - Parallel async pre-fetch via `asyncio.gather(get_persona, recall_memories, fetch_prompt_urls)`.
   - Tool planning capped at `8500` chars on `node01`.
   - `DRY` sampler (`dry_multiplier=0.8`, `dry_base=1.75`, `dry_allowed_length=2`, `dry_penalty_last_n=512`) and `repeat_last_n=128` on conversational/mode turns.
   - Prometheus metrics (`/metrics`).

### D. Verify Gateway Logic With Unit Tests Before Building Docker
```bash
cd ~/Deploying-ChatBot/gateway
python3 -m pytest -v
# Expected: 25 passed
```

---

## Phase 4: Hand-Writing Docker, Caddy, SearXNG & Prometheus (`node01`)

1. **Install Docker & Compose v2 on `node01`:**
```bash
sudo apt-get install -y docker.io docker-compose-v2
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
```

2. **Create `deploy/Caddyfile`** (unbuffered SSE streaming via `flush_interval -1`):
```caddyfile
:80 {
	encode gzip

	reverse_proxy open-webui:8080 {
		flush_interval -1
		header_up X-Real-IP {remote_host}
	}
}
```

3. **Create `deploy/searxng/settings.yml`** (enables JSON API for `labai-gateway`):
```yaml
use_default_settings: true

server:
  limiter: false
  image_proxy: true

search:
  safe_search: 0
  formats:
    - html
    - json
```

4. **Create `deploy/prometheus.yml`**:
```yaml
global:
  scrape_interval: 2s
  evaluation_interval: 2s

scrape_configs:
  - job_name: "labai-gateway"
    static_configs:
      - targets: ["gateway:8000"]

  - job_name: "llama-tier1-node01"
    static_configs:
      - targets: ["host.docker.internal:8081"]

  - job_name: "llama-tier2-node01"
    static_configs:
      - targets: ["host.docker.internal:8082"]

  - job_name: "llama-tier3-node02"
    static_configs:
      - targets: ["192.168.9.135:8083"]

  - job_name: "node01-system"
    static_configs:
      - targets: ["node-exporter:9100"]

  - job_name: "node02-system"
    static_configs:
      - targets: ["192.168.9.135:9100"]
```

5. **Create `deploy/.env.example` and `deploy/.env` with real secrets:**
```bash
cat <<'EOF' > ~/Deploying-ChatBot/deploy/.env.example
WEBUI_SECRET_KEY=replace-with-openssl-rand-hex-32
SEARXNG_SECRET_KEY=replace-with-openssl-rand-hex-32
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD=change-me-in-dot-env
WORKER_IP=192.168.9.135
LABAI_ENABLE_ROUTING_BADGE=false
LABAI_ENABLE_THINK_STEERING=true
LABAI_ENABLE_AUTO_WEB_SEARCH=true
LABAI_ENABLE_LONG_TERM_MEMORY=true
LABAI_VISION_ENABLED=true
LABAI_TIER1_VISION_ENABLED=false
LABAI_NODE1_MAX_CONCURRENT=3
LABAI_USER_TOKEN_QUOTA=10000
TZ=Asia/Dhaka
EOF

cd ~/Deploying-ChatBot/deploy
cp .env.example .env
sed -i "s/replace-with-openssl-rand-hex-32/$(openssl rand -hex 32)/" .env
sed -i "s/replace-with-openssl-rand-hex-32/$(openssl rand -hex 32)/" .env
```

6. **Create `deploy/docker-compose.yml` (all 8 containers pinned to E-cores `cpuset: "16-19"`):**
```yaml
services:
  caddy:
    image: caddy:2-alpine
    container_name: labai-caddy
    restart: unless-stopped
    cpuset: "16-19"
    ports:
      - "80:80"
      - "8080:80"
    volumes:
      - ./Caddyfile:/etc/caddy/Caddyfile:ro
      - caddy_data:/data
    depends_on:
      - open-webui
    networks:
      - labai-net

  open-webui:
    image: ghcr.io/open-webui/open-webui:main
    container_name: labai-openwebui
    restart: unless-stopped
    cpuset: "16-19"
    ports:
      - "3000:8080"
    environment:
      - WEBUI_SECRET_KEY=${WEBUI_SECRET_KEY:-change-me-webui-secret}
      - OPENAI_API_BASE_URL=http://gateway:8000/v1
      - OPENAI_API_KEY=labai-local-key
      - ENABLE_OLLAMA_API=false
      - ENABLE_FORWARD_USER_INFO_HEADERS=true
      - ENABLE_CODE_INTERPRETER=true
      - ENABLE_MEMORY=false
      - ENABLE_RAG_WEB_SEARCH=true
      - RAG_WEB_SEARCH_ENGINE=searxng
      - SEARXNG_QUERY_URL=http://searxng:8080/search?q=<query>
      - DEFAULT_MODELS=labai-auto
      - WEBUI_NAME=LabAI Campus Assistant
    volumes:
      - openwebui_data:/app/backend/data
    depends_on:
      - gateway
      - searxng
    networks:
      - labai-net

  gateway:
    build:
      context: ../gateway
      dockerfile: Dockerfile
    container_name: labai-gateway
    restart: unless-stopped
    cpuset: "16-19"
    ports:
      - "8000:8000"
    extra_hosts:
      - "host.docker.internal:host-gateway"
    environment:
      - LABAI_TIER1_URL=${LABAI_TIER1_URL:-http://host.docker.internal:8082}
      - LABAI_TIER2_URL=${LABAI_TIER2_URL:-http://host.docker.internal:8082}
      - LABAI_TIER3_URL=http://${WORKER_IP:-192.168.9.135}:8083
      - LABAI_TIER1_SUPPORTS_THINKING=${LABAI_TIER1_SUPPORTS_THINKING:-false}
      - LABAI_TIER2_SUPPORTS_THINKING=${LABAI_TIER2_SUPPORTS_THINKING:-false}
      - LABAI_TIER3_SUPPORTS_THINKING=${LABAI_TIER3_SUPPORTS_THINKING:-true}
      - LABAI_NODE1_MAX_CONCURRENT=${LABAI_NODE1_MAX_CONCURRENT:-3}
      - LABAI_REDIS_URL=redis://redis:6379/0
      - LABAI_SEARXNG_URL=http://searxng:8080
      - LABAI_ENABLE_ROUTING_BADGE=${LABAI_ENABLE_ROUTING_BADGE:-false}
      - LABAI_ENABLE_THINK_STEERING=${LABAI_ENABLE_THINK_STEERING:-true}
      - LABAI_ENABLE_AUTO_WEB_SEARCH=${LABAI_ENABLE_AUTO_WEB_SEARCH:-true}
      - LABAI_ENABLE_LONG_TERM_MEMORY=${LABAI_ENABLE_LONG_TERM_MEMORY:-true}
      - LABAI_VISION_ENABLED=${LABAI_VISION_ENABLED:-true}
      - LABAI_TIER1_VISION_ENABLED=${LABAI_TIER1_VISION_ENABLED:-false}
      - LABAI_USER_TOKEN_QUOTA=${LABAI_USER_TOKEN_QUOTA:-10000}
      - TZ=${TZ:-Asia/Dhaka}
    depends_on:
      - redis
    networks:
      - labai-net

  redis:
    image: redis:7-alpine
    container_name: labai-redis
    restart: unless-stopped
    cpuset: "16-19"
    command: ["redis-server", "--maxmemory", "256mb", "--maxmemory-policy", "allkeys-lru"]
    networks:
      - labai-net

  searxng:
    image: searxng/searxng:latest
    container_name: labai-searxng
    restart: unless-stopped
    cpuset: "16-19"
    environment:
      - SEARXNG_SECRET=${SEARXNG_SECRET_KEY:-change-me-searxng-secret}
    volumes:
      - ./searxng/settings.yml:/etc/searxng/settings.yml:ro
    networks:
      - labai-net

  node-exporter:
    image: prom/node-exporter:latest
    container_name: labai-node01-exporter
    restart: unless-stopped
    cpuset: "16-19"
    pid: host
    command:
      - "--path.rootfs=/host"
    volumes:
      - "/:/host:ro,rslave"
    networks:
      - labai-net

  prometheus:
    image: prom/prometheus:latest
    container_name: labai-prometheus
    restart: unless-stopped
    cpuset: "16-19"
    extra_hosts:
      - "host.docker.internal:host-gateway"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus_data:/prometheus
    networks:
      - labai-net

  grafana:
    image: grafana/grafana:latest
    container_name: labai-grafana
    restart: unless-stopped
    cpuset: "16-19"
    ports:
      - "3001:3000"
    environment:
      - GF_SECURITY_ADMIN_USER=${GRAFANA_ADMIN_USER:-admin}
      - GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_ADMIN_PASSWORD:-admin}
      - GF_USERS_ALLOW_SIGN_UP=false
      - GF_DASHBOARDS_MIN_REFRESH_INTERVAL=1s
    volumes:
      - ./grafana/provisioning:/etc/grafana/provisioning:ro
      - grafana_data:/var/lib/grafana
    depends_on:
      - prometheus
    networks:
      - labai-net

networks:
  labai-net:
    driver: bridge

volumes:
  caddy_data:
  openwebui_data:
  prometheus_data:
  grafana_data:
```

7. **Build and launch the stack, then wait for OpenWebUI first-boot initialization:**
```bash
cd ~/Deploying-ChatBot/deploy
sudo docker compose up -d --build
sudo docker logs -f labai-openwebui
# Wait for: "Application startup complete."
```

---

## Phase 5: Going Public With Tailscale Funnel & Multi-User Controls

1. **Expose Caddy (`:80`) over permanent public HTTPS:**
```bash
sudo tailscale funnel --bg 80
sudo tailscale funnel status
# Prints: https://<node>.<tailnet>.ts.net (Funnel on)
```
2. **OpenWebUI Admin Setup (`https://<node>.<tailnet>.ts.net/`):**
   - Create the first Admin account.
   - **Admin Panel → Settings → General**: Enable **New Sign Ups** (`user` for instant access or `pending` for manual approval).
   - **Admin Panel → Settings → Models**: Edit each model you want friends to see and change **Visibility** from **Private** → **Public** (keep private modes like `labai-seductive` set to **Private**).
3. **Inspecting Databases By Hand:**
   - **SQLite (users, chats, settings):** `/var/lib/docker/volumes/deploy_openwebui_data/_data/webui.db`
   - **Redis (caches, memories, quotas):**
     ```bash
     sudo docker exec labai-redis redis-cli KEYS '*'
     ```

---

## Phase 6: Real-World Debugging Log (Problems Hit & Exact Fixes)

| Symptom | Root Cause Found | Exact Manual Fix |
|---|---|---|
| **`node01` down to `84 MiB` RAM + `4 GB` swap maxed** | Running 2 models (`tier1` + `tier2`) alongside 7 Docker containers on `14.88 GiB` RAM | Stopped/removed `llama-tier1`, switched `node01` to solo `Gemma-3-4B` (`--ctx-size 12288 --parallel 3`), freeing `~10 GiB` RAM |
| **`HTTP 502` right after fresh `docker compose up`** | Caddy boots in `0.4s` while OpenWebUI takes `~30–60s` downloading `all-MiniLM-L6-v2` | Check `sudo docker logs --tail 30 labai-openwebui` and wait for `Application startup complete` |
| **`HTTP 500` when uploading images** | Text-only `llama-server` rejects OpenAI `image_url` payloads | Added `strip_image_attachments()` before tool planning and set `LABAI_VISION_ENABLED=true` with `--mmproj` |
| **Broken tokens (`Iam`, `Iarch`, `oring`) & verbatim turn copying** | Gemma 3 SentencePiece tokenizer over-penalized `"I"` when `frequency_penalty > 0` and `repeat_last_n=256` | Set `frequency_penalty=0.0`, `repeat_penalty=1.05`, `repeat_last_n=128`, plus `DRY` (`dry_multiplier=0.8`) |
| **`HTTP 400 Bad Request` when pasting `router.py` (`28k` chars) into `labai-pro`** | Single oversized message bypassed `trim_messages_for_ctx()` (`kept_rev` empty) and `_run_tool_planning` sent untrimmed text to `node01` (`4096` slot) | Added `_truncate_message_content()` inside `trim_messages_for_ctx()` (`<=9500` chars `node01`, `<=24000` `node02`) and capped tool planning at `8500` chars |
| **`labai-pro` acting like a girlfriend on `"hey"`** | `labai-pro` shared `BASE_SYSTEM_PROMPT` with `is_conversational=True` | Added dedicated `PRO_SYSTEM_PROMPT` and forced `is_conversational=False` for `labai-pro` |
| **Friends sign up & see zero models** | OpenWebUI defaults all newly registered models to **Private** (Admin-only) | In OpenWebUI **Admin → Settings → Models**, change **Visibility** to **Public** |
| **Gemma 3 4B mixing up anatomy / stalling in `labai-seductive`** | 4B general model attention limit; `node02` only has `14 GiB` RAM | Routed `labai-seductive` to `node02:8083` (`PRO`) and added hot-swappable `L3-8B-Stheno-v3.2` (`4.9 GiB` used, `9 GiB` available) |
| **`labai-therapist` tone changed after `memory clear`** | Clearing Redis removed cross-chat user context (`recalled_memory=None`) | Normal behavior; rebuilds over chats or can be anchored with few-shot examples in `MODE_CONFIGS` |
