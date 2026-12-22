"""Client-owned OpenSSH sessions. Only FIT source and a per-session token cross the tunnel."""

import base64
import hashlib
import io
import json
import secrets
import shlex
import shutil
import socket
import subprocess
import time
import zipfile
from pathlib import Path

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from fit.server.security import is_loopback_host


class Install(BaseModel):
    model_config = ConfigDict(extra="forbid")
    destination: str = Field(
        pattern=r"^(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*$", max_length=254
    )
    port: int = Field(default=22, ge=1, le=65535)
    name: str = Field(min_length=1, max_length=80)
    install: bool = False


def bundle():
    src = Path(__file__).resolve().parents[1]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(src.rglob("*")):
            if (
                path.suffix in {".py", ".yaml", ".yml"}
                and path.is_file()
                and not path.is_symlink()
                and "ui_dist" not in path.parts
            ):
                z.writestr(
                    zipfile.ZipInfo(path.relative_to(src.parent).as_posix()),
                    path.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
        recipe = src.parent / "configs/thai470.yaml"
        if recipe.exists() and "fit/hybrid/thai470.yaml" not in z.namelist():
            z.writestr(zipfile.ZipInfo("fit/hybrid/thai470.yaml"), recipe.read_bytes())
    return buffer.getvalue()


# Constant command. Configuration travels through stdin, never shell arguments.
REMOTE = r"""
import sys,os,subprocess,base64,json,shutil,hashlib,io,zipfile
from pathlib import Path
os.umask(0o077)
data=json.loads(sys.stdin.buffer.readline())
base=Path.home()/".local/share/fit"
server=shutil.which("fit-server")
if server:
    command=[server]
else:
    if sys.version_info<(3,11): sys.exit(41)
    code=base/data["revision"]
    python=base/"env/bin/python"
    if not (code/".ready").exists():
        if not data["install"]: sys.exit(42)
        raw=base64.b64decode(data["source"])
        if hashlib.sha256(raw).hexdigest()!=data["revision"]: sys.exit(43)
        code.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as z: z.extractall(code)
        with (base/"install.log").open("w") as log:
            def run(args):
                if subprocess.call(args,stdout=log,stderr=log,stdin=subprocess.DEVNULL): sys.exit(43)
            if not python.exists(): run([sys.executable,"-m","venv","--system-site-packages",str(base/"env")])
            run([str(python),"-m","pip","install","--no-input",*data["deps"]])
            os.chdir(code)
            run([str(python),"-m","fit.server.headless","--help"])
        (code/".ready").touch()
    os.chdir(code)
    # Detached training workers start from their own project directories.
    os.environ["PYTHONPATH"]=os.pathsep.join(filter(None,(str(code),os.environ.get("PYTHONPATH"))))
    command=[str(python),"-m","fit.server.headless"]
os.environ["FIT_SERVER_TOKEN"]=data["token"]
base.mkdir(parents=True,exist_ok=True)
with (base/"server.log").open("ab") as log:
    child=subprocess.Popen(command+["--host","127.0.0.1","--port",str(data["port"]),"--projects-root",str(Path.home()/"FIT_Projects"),"--quiet-token"],stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    import threading
    def close():
        sys.stdin.buffer.read()
        if child.poll() is None: child.terminate()
    threading.Thread(target=close,daemon=True).start()
    sys.exit(child.wait())
"""


def stop(process):
    if process and process.poll() is None:
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.terminate()


def connect(state, req):
    if state.security.mode != "local" or not is_loopback_host(state.security.bind_host):
        raise HTTPException(403, "SSH setup is available from a local FIT client only.")
    ssh = shutil.which("ssh")
    if not ssh:
        raise HTTPException(400, "Install the OpenSSH client first.")
    hint = f"{req.destination}:{req.port}"
    existing = next(
        (n for n in state.nodes.list_nodes() if n.name.casefold() == req.name.strip().casefold()),
        None,
    )
    if existing and existing.ssh_hint != hint:
        raise HTTPException(409, "Choose a different name for this SSH connection.")
    if existing and existing.id in state.tunnels and state.tunnels[existing.id].poll() is None:
        return existing.to_public_dict()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        local = listener.getsockname()[1]
    remote = 20000 + secrets.randbelow(30000)
    token = secrets.token_urlsafe(40)
    if not req.name.strip():
        raise HTTPException(400, "Enter a name for this server.")
    src = bundle()
    payload = {
        "token": token,
        "port": remote,
        "revision": hashlib.sha256(src).hexdigest(),
        "install": req.install,
        "source": base64.b64encode(src).decode() if req.install else "",
        "deps": [
            "torch>=2.7",
            "numpy>=1.26",
            "polars>=1.35,<2",
            "pydantic>=2.10,<3",
            "PyYAML",
            "regex",
            "tokenizers>=0.21",
            "typer>=0.15",
            "nvidia-ml-py",
            "datasketch",
            "safetensors",
            "fastapi>=0.115",
            "uvicorn[standard]",
            "httpx",
            "websockets>=15,<18",
            "python-multipart",
            "google-cloud-storage>=3,<4",
            "huggingface-hub>=1,<3",
            "transformers==5.27.1",
        ],
    }
    cmd = [
        ssh,
        "-T",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oExitOnForwardFailure=yes",
        "-oForwardAgent=no",
        "-oControlMaster=no",
        "-oControlPath=none",
        "-oConnectTimeout=12",
        "-oServerAliveInterval=30",
        "-p",
        str(req.port),
        "-L",
        f"127.0.0.1:{local}:127.0.0.1:{remote}",
        req.destination,
        "python3 -c "
        + shlex.quote(
            "import base64;exec(base64.b64decode("
            + repr(base64.b64encode(REMOTE.encode()).decode())
            + "))"
        ),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    url = f"http://127.0.0.1:{local}"
    try:
        proc.stdin.write(json.dumps(payload).encode() + b"\n")
        proc.stdin.flush()
        deadline = time.monotonic() + 1200
        with httpx.Client(trust_env=False, timeout=3) as client:
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    check = client.get(
                        url + "/api/server/info", headers={"Authorization": "Bearer " + token}
                    )
                    if check.is_success and check.json().get("mode") == "headless":
                        break
                except (httpx.HTTPError, ValueError):
                    pass
                time.sleep(1)
            else:
                raise HTTPException(
                    502,
                    {
                        41: "Python 3.11+ is required.",
                        42: "FIT is missing. Select Install if missing.",
                        43: "Check ~/.local/share/fit/install.log on the server.",
                        127: "Install Python 3 on this Linux host first.",
                    }.get(
                        proc.poll(),
                        "SSH setup failed. Check the saved host key, SSH agent, port and remote server.log.",
                    ),
                )
        if existing:
            node = state.nodes.update_node(
                existing.id, url=url, token=token, token_provided=True, persist_token=False
            )
        else:
            node = state.nodes.add_node(
                name=req.name,
                url=url,
                token=token,
                persist_token=False,
                transport="ssh_tunnel",
                ssh_hint=hint,
            )
        state.tunnels[node.id] = proc
        return node.to_public_dict()
    except Exception as exc:
        stop(proc)
        if isinstance(exc, BrokenPipeError):
            raise HTTPException(
                502, "SSH closed. Verify the host key and key-based login first."
            ) from exc
        raise
