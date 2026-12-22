"""Generic SSH ComputeProvider adapter integrated with FIT NodeRegistry."""

from __future__ import annotations

import json
import logging
import shlex
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, Any

from fit.orchestration.providers import Estimate, Execution, Poll, StorageProvider
from fit.orchestration.spec import State, Telemetry

if TYPE_CHECKING:
    from fit.server.nodes import NodeRecord, NodeRegistry

logger = logging.getLogger(__name__)


class GenericSSHProvider:
    """Runs portable fit-runner bundles on any saved SSH FIT node."""

    provider_id = "generic_ssh"

    def __init__(
        self,
        nodes: NodeRegistry | None = None,
        *,
        http_client: Any | None = None,
    ) -> None:
        self.nodes = nodes
        self._http_client = http_client

    def _list_nodes(self) -> list[NodeRecord]:
        return self.nodes.list_nodes() if self.nodes is not None else []

    def is_available(self) -> bool:
        return bool(self._list_nodes())

    def _pick_node(self, node_id: str | None = None) -> NodeRecord:
        nodes = self._list_nodes()
        if not nodes:
            raise ValueError("No remote SSH nodes configured. Add a server first.")
        if node_id:
            for n in nodes:
                if n.id == node_id or n.name == node_id:
                    return n
            raise ValueError(f"Unknown SSH node: {node_id}")
        return nodes[0]

    def validate_auth(self) -> None:
        self._pick_node()

    def get_quota_or_balance(self) -> dict[str, Any]:
        nodes = self._list_nodes()
        return {"metered": False, "nodes_count": len(nodes), "configured": bool(nodes)}

    def list_hardware_options(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for n in self._list_nodes():
            hw = (n.last_health or {}).get("hardware") or {}
            out.append(
                {
                    "id": n.id,
                    "name": n.name,
                    "url": n.url,
                    "ssh_hint": n.ssh_hint,
                    "device": hw.get("name") or hw.get("device") or "unknown",
                    "vram_gb": round(float(hw.get("total_bytes") or 0) / 1024**3, 2) if hw.get("total_bytes") else None,
                    "status": (n.last_health or {}).get("status", "unknown"),
                }
            )
        return out

    def estimate_cost(self, execution: Execution) -> Estimate:
        warnings: list[str] = []
        if not self._list_nodes():
            warnings.append("No remote SSH nodes registered yet.")
        return Estimate(transfer_bytes=0, vram_fits=None, hourly_rate=0.0, unit="USD", total=0.0, warnings=warnings)

    def provision(self, execution: Execution) -> dict[str, Any]:
        node = self._pick_node(execution.target_options.get("node_id"))
        return {
            **execution.handle,
            "node_id": node.id,
            "node_name": node.name,
            "ssh_hint": node.ssh_hint,
            "url": node.url,
            "hourly_rate": 0.0,
            "unit": "USD",
        }

    def sync_in(self, execution: Execution, storage: StorageProvider) -> None:
        storage.sync_in(execution)

    def _node_request(self, node: NodeRecord, method: str, path: str, json_body: dict[str, Any] | None = None) -> dict[str, Any]:
        import httpx

        url = f"{node.url.rstrip('/')}{path}"
        if self._http_client is not None:
            resp = self._http_client.request(method, url, headers=node.auth_headers(), json=json_body, timeout=20)
        else:
            with httpx.Client(timeout=20, verify=node.ssl_verify_arg(), trust_env=False) as client:
                resp = client.request(method, url, headers=node.auth_headers(), json=json_body)
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def start_job(self, execution: Execution) -> dict[str, Any]:
        node = self._pick_node(execution.handle.get("node_id"))
        ssh_bin = shutil.which("ssh")
        if node.ssh_hint and ssh_bin and not self._http_client:
            host_part, _, port_str = node.ssh_hint.rpartition(":")
            dest = host_part or node.ssh_hint
            port = port_str if port_str.isdigit() else "22"
            remote_dir = f"~/fit_jobs/{execution.spec.job_id}"
            spec_text = (execution.folder / "job_spec.json").read_text(encoding="utf-8")
            fit_text = (execution.folder / "fit.yaml").read_text(encoding="utf-8")
            subprocess.run(
                [ssh_bin, "-oBatchMode=yes", "-p", port, dest, f"mkdir -p {remote_dir} && cat > {remote_dir}/job_spec.json"],
                input=spec_text,
                text=True,
                capture_output=True,
                check=False,
                timeout=20,
            )
            subprocess.run(
                [ssh_bin, "-oBatchMode=yes", "-p", port, dest, f"cat > {remote_dir}/fit.yaml"],
                input=fit_text,
                text=True,
                capture_output=True,
                check=False,
                timeout=20,
            )
            subprocess.run(
                [
                    ssh_bin,
                    "-oBatchMode=yes",
                    "-p",
                    port,
                    dest,
                    (
                        f"nohup python3 -m fit.workers.runner --job-spec {remote_dir}/job_spec.json "
                        f"--project-dir {remote_dir} > {remote_dir}/stdout.log 2>&1 < /dev/null & "
                        f"echo $! > {remote_dir}/runner.pid"
                    ),
                ],
                text=True,
                capture_output=True,
                check=False,
                timeout=20,
            )
            return {**execution.handle, "transport": "ssh", "remote_dir": remote_dir}
        res = self._node_request(
            node,
            "POST",
            "/api/queue/jobs",
            json_body={
                "task": execution.spec.task.model_dump(mode="json", exclude_none=True),
                "provider_id": "local_gpu",
                "storage_id": "local",
                "limits": execution.limits.model_dump(mode="json"),
            },
        )
        remote_job_id = (res.get("job") or {}).get("id")
        return {**execution.handle, "transport": "headless_api", "remote_job_id": remote_job_id}

    def poll_telemetry(self, execution: Execution, cursor: int) -> Poll:
        if execution.handle.get("transport") == "headless_api" and execution.handle.get("remote_job_id"):
            node = self._pick_node(execution.handle.get("node_id"))
            rid = execution.handle["remote_job_id"]
            data = self._node_request(node, "GET", f"/api/queue/jobs/{rid}")
            job = data.get("job") or {}
            samples = []
            if job.get("telemetry"):
                samples.append(Telemetry.model_validate(job["telemetry"]))
            state_str = job.get("state")
            outcome = State(state_str) if state_str in ("COMPLETED", "FAILED", "CANCELLED", "PREEMPTED") else None
            return Poll(outcome, samples, cursor + len(samples), job.get("error"))
        return Poll(None, [], cursor)

    def stream_logs(self, execution: Execution, cursor: int) -> tuple[list[dict[str, Any]], int]:
        if execution.handle.get("transport") == "headless_api" and execution.handle.get("remote_job_id"):
            try:
                node = self._pick_node(execution.handle.get("node_id"))
                rid = execution.handle["remote_job_id"]
                data = self._node_request(node, "GET", f"/api/queue/jobs/{rid}/logs?cursor={int(cursor)}")
                return data.get("logs") or [], int(data.get("cursor", cursor))
            except Exception:  # noqa: BLE001
                return [], cursor
        return [{"ts": time.time(), "level": "INFO", "message": "SSH job dispatched."}] if cursor == 0 else [], 1

    def sync_out(self, execution: Execution, storage: StorageProvider) -> str | None:
        return storage.sync_out(execution)

    def request_cancel(self, execution: Execution, *, force: bool = False) -> None:
        if execution.handle.get("transport") == "headless_api" and execution.handle.get("remote_job_id"):
            node = self._pick_node(execution.handle.get("node_id"))
            self._node_request(
                node,
                "POST",
                f"/api/queue/jobs/{execution.handle['remote_job_id']}/cancel",
                json_body={"force": force},
            )
            return
        ssh_bin = shutil.which("ssh")
        if execution.handle.get("ssh_hint") and ssh_bin and execution.handle.get("remote_dir"):
            host_part, _, port_str = str(execution.handle["ssh_hint"]).rpartition(":")
            dest = host_part or str(execution.handle["ssh_hint"])
            port = port_str if port_str.isdigit() else "22"
            rdir = shlex.quote(str(execution.handle["remote_dir"]))
            subprocess.run(
                [ssh_bin, "-oBatchMode=yes", "-p", port, dest, f"touch {rdir}/cancel.request"],
                check=False,
                capture_output=True,
                timeout=10,
            )

    def cancel_and_teardown(self, execution: Execution, outcome: State, *, force: bool = False) -> None:
        if force:
            try:
                self.request_cancel(execution, force=True)
            except Exception as exc:  # noqa: BLE001
                logger.debug("SSH force cancel best-effort skipped: %s", exc)
        _ = json  # keep clean module contract
