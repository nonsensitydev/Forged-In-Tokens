# FIT Headless Server, Secure Remote Connectivity, and Job-Level Clustering

Forged In Tokens (FIT) supports running headless compute servers on remote Linux/Windows GPU machines and connecting to them securely from your local FIT Studio workstation. You can switch between **Local** and any named remote FIT server per browser tab, inspect live hardware and disk resources, stream WebSocket telemetry, and dispatch independent jobs to multiple nodes.

## Scope and Honest Guarantees

- **Single-owner trusted compute**: FIT provides privileged filesystem browsing (`/api/fs/*`), project management, and local worker execution APIs. Only deploy headless FIT servers for yourself or a trusted private team where authenticated callers are authorized to control that host.
- **Job-level multi-node cluster (no DDP/FSDP gradient sync)**: The multi-node cluster panel lets you monitor resources and dispatch independent FIT jobs (training runs, data preparation, hardware probes, exports, or custom `/api/*` tasks) across multiple FIT servers in parallel. Each server runs standalone worker processes against its own local storage and checkpoints. FIT does **not** perform multi-node distributed gradient synchronization (DDP/FSDP/AllReduce across nodes).

---

## 1. Starting a Headless FIT Server

Run the standalone headless server module on the remote GPU machine:

```bash
python -m fit.server.headless \
  --name "RTX 5090 Lab" \
  --projects-root /data/fit_projects \
  --port 8420
```

Safe defaults applied automatically:

- **Loopback bind (`--host 127.0.0.1`)**: Not exposed to the LAN or internet by default. Designed for SSH local port forwarding.
- **Bearer token authentication enabled by default**: If `FIT_SERVER_TOKEN` is not set and `--token-file` is not passed, a 256-bit `fit_...` token is generated and printed once to stderr (or written to a `0600` file via `--write-token-file /path/to/token --quiet-token`).
- **No raw `--token` CLI argument**: Tokens are read from `FIT_SERVER_TOKEN`, `--token-file`, or CSPRNG generation so secrets never appear in `ps` output or shell history.
- **UI disabled by default (`--no-serve-ui`)**: Runs as an API + WebSocket compute node unless `--serve-ui` is explicitly enabled.

### Providing a Fixed Token Safely

```bash
# Option A: restricted token file (chmod 600)
python -m fit.server.headless --token-file ~/.config/fit/server.token --projects-root /data/fit_projects

# Option B: environment variable
export FIT_SERVER_TOKEN="$(python -c 'import secrets; print("fit_" + secrets.token_urlsafe(32))')"
python -m fit.server.headless --projects-root /data/fit_projects
```

### Optional Filesystem Hardening

If you want to limit `/api/fs/*` on a headless node:

```bash
# Restrict directory browsing to a specific root folder
python -m fit.server.headless --projects-root /data/fit_projects --fs-root /data

# Or disable /api/fs/* completely
python -m fit.server.headless --projects-root /data/fit_projects --disable-fs-browse
```

---

## 2. Recommended Secure Transports

### Option A: SSH Local Port Forwarding (Recommended)

Keep the headless FIT server bound to `127.0.0.1:8420` on the remote host and forward a local port from your workstation:

```bash
ssh -N -L 8421:127.0.0.1:8420 user@gpu-server
```

Then in FIT Studio (**Server Selector -> Add FIT server**):

- **Transport**: `SSH tunnel`
- **Server base URL**: `http://127.0.0.1:8421`
- **Bearer token**: paste the headless server's token
- Click **Test connection**, then **Save server**.

Traffic between your machine and the GPU server is encrypted and authenticated by SSH, and FIT additionally enforces bearer-token authentication on every HTTP and WebSocket request.

### Option B: Direct HTTPS/WSS or TLS Reverse Proxy

Native TLS via uvicorn:

```bash
python -m fit.server.headless \
  --host 0.0.0.0 \
  --port 8420 \
  --ssl-certfile /etc/fit/tls/fullchain.pem \
  --ssl-keyfile /etc/fit/tls/privkey.pem \
  --allowed-host gpu-box.internal \
  --token-file /etc/fit/server.token
```

Behind a TLS-terminating reverse proxy (Caddy, nginx, or Tailscale Serve) forwarding to `127.0.0.1:8420`:

```bash
python -m fit.server.headless \
  --host 127.0.0.1 \
  --port 8420 \
  --allowed-host gpu-box.example.com \
  --token-file /etc/fit/server.token
```

If you must bind a non-loopback interface behind an internal TLS terminator without native `--ssl-certfile`, FIT requires both authentication and explicit `--allow-insecure-http` opt-in. Non-loopback `--no-auth` is always refused.

---

## 3. How Local Studio Proxying and Per-Tab Isolation Work

When you run FIT Studio locally (`fit studio`) and select a remote server in the top ribbon **Server Selector**:

1. **All relative `/api/*` and `/ws/*` calls proxy transparently through your local FIT server** (including `/api/projects`, `/api/fs/*`, `/api/runs`, `/api/data/upload-parquets`, `/ws/stream`, and new feature routes such as `/api/posttrain/*` and `/api/conversation/*`).
2. **Per-client / per-tab isolation**: Each browser tab tracks a non-secret tab-scoped ID and target node ID in `sessionStorage` and sends `X-FIT-Target-Node` / `X-FIT-Client-Id` headers (and `?node=<opaque_id>` for `/ws/*` proxy routing). Tab A can control `Node Alpha` while Tab B controls `Local` or `Node Beta` simultaneously.
3. **Secrets stay off the browser**:
   - Remote bearer tokens are stored only on your local FIT server (`<projects_root>/.fit_servers.json` with `0600` permissions on POSIX, or RAM-only when you uncheck *Persist token on local FIT server disk*).
   - Tokens are **never** stored in browser `localStorage`, **never** placed in URL query strings, **never** returned in API responses, and redacted from server logs.
   - Upstream HTTP and WebSocket connections send `Authorization: Bearer <token>` headers only.
4. **Clean server switching**: Switching servers disconnects the active WebSocket stream, clears Zustand project/config/telemetry/log state, switches the routing target, reconnects WebSocket telemetry to the new server, and reloads fresh projects/hardware/runs so stale state from the previous machine cannot leak.

---

## 4. Security Defenses Built Into `fit.server.security`

| Threat | Mitigation |
| --- | --- |
| Unauthenticated remote API / FS / WS access | Pure ASGI `SecurityMiddleware` enforces constant-time (`hmac.compare_digest`) Bearer token verification on every `/api/*` and `/ws/*` route when `require_auth=True` (including future routers). |
| Secret leakage in URLs / logs / `localStorage` | Query parameters named `token`, `api_key`, `access_token`, `secret`, `password`, etc. are rejected (`400` / WS `4400`). `SecretRedactingFilter` scrubs tokens from logs. UI never writes tokens to `localStorage`. |
| DNS rebinding against `127.0.0.1` | Validates HTTP `Host` header on every HTTP and WebSocket request; only loopback hosts, `bind_host`, and explicit `--allowed-host` entries are accepted (`403 ForbiddenHost`). |
| Cross-Origin CSRF & Cross-Site WebSocket Hijacking (CSWSH) | Replaces wildcard CORS with strict `Origin` validation (same-origin or explicit `--cors-origin`). Untrusted origins and `Origin: null` are blocked (`403 ForbiddenOrigin`). |
| Proxy loops | Tracks `X-FIT-Proxy-Hop` and rejects recursive hops with `508 Loop Detected`. |
| Browser direct login to headless `--serve-ui` | `POST /api/server/auth/session` exchanges a bearer token in the JSON body for an `HttpOnly; SameSite=Strict` HMAC-derived session cookie (plus `Secure` on HTTPS). |

---

## 5. Multi-Node Job Cluster API

All cluster management endpoints run locally on the control plane (never proxied):

- `GET /api/server/nodes` — list Local + saved remote nodes (redacted metadata only)
- `POST /api/server/nodes` / `PUT /api/server/nodes/{id}` / `DELETE /api/server/nodes/{id}` — manage named servers
- `POST /api/server/nodes/{id}/test` and `POST /api/server/nodes/test-draft` — probe latency, auth, GPU/RAM/disk, projects, and active jobs
- `GET /api/server/cluster/overview` — concurrent live health and job inventory across Local + all registered nodes
- `POST /api/server/cluster/dispatch` — dispatch one or more independent jobs (`train`, `sft`, `dpo`, `prepare`, `probe`, `benchmark`, `export_hf`, `export_model_card`, or `custom`) across selected nodes concurrently
- `POST /api/server/cluster/nodes/{node_id}/jobs/{job_id}/cancel` — cancel a job on a specific node
