"""Standalone headless FIT server CLI (`python -m fit.server.headless`).

Safe defaults:
- Binds to 127.0.0.1:8420 (loopback-only, designed for SSH port forwarding).
- Requires bearer token authentication by default (from FIT_SERVER_TOKEN, --token-file,
  or auto-generated 256-bit token).
- Refuses non-loopback binds without authentication, and refuses non-loopback plaintext HTTP
  unless TLS certs (--ssl-certfile/--ssl-keyfile) or explicit --allow-insecure-http is passed.
- Never accepts raw tokens as CLI arguments (prevents leaking secrets into `ps` or shell history).
"""

from __future__ import annotations

import logging
import os
import socket
import sys
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from fastapi import FastAPI

from fit.server.app import create_app
from fit.server.security import (
    SecretRedactingFilter,
    ServerSecurityConfig,
    generate_token,
    is_loopback_host,
    token_fingerprint,
)

cli = typer.Typer(
    name="fit-server",
    help="Headless FIT compute server with bearer-token authentication and SSH/TLS remote access.",
    add_completion=False,
    pretty_exceptions_enable=False,
)


def _write_token_file(path: Path, token: str) -> None:
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    raw = (token + "\n").encode("utf-8")
    if os.name != "nt":
        fd = os.open(str(resolved), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, raw)
        finally:
            os.close(fd)
        os.chmod(resolved, 0o600)
    else:
        resolved.write_bytes(raw)


def resolve_headless_token(
    *,
    host: str,
    token_env: str = "FIT_SERVER_TOKEN",
    token_file: Path | None = None,
    write_token_file: Path | None = None,
    generate_if_missing: bool = True,
    no_auth: bool = False,
) -> tuple[str | None, str, bool]:
    """Resolve auth token safely from file, environment, or CSPRNG without CLI arg exposure.

    Returns (token, token_source, was_generated).
    """
    if no_auth:
        if not is_loopback_host(host):
            raise ValueError(
                f"--no-auth is forbidden when binding to non-loopback host {host!r}. "
                "Remote FIT servers expose privileged filesystem and compute APIs and must require authentication."
            )
        return None, "none", False

    if token_file is not None:
        tf = token_file.expanduser().resolve()
        if not tf.is_file():
            raise FileNotFoundError(f"Token file not found: {tf}")
        tok = tf.read_text(encoding="utf-8").strip()
        if len(tok) < 16:
            raise ValueError("Token in --token-file must be at least 16 characters long.")
        return tok, "file", False

    env_val = (os.environ.get(token_env) or "").strip() if token_env else ""
    if env_val:
        if len(env_val) < 16:
            raise ValueError(
                f"Token in environment variable {token_env} must be at least 16 characters."
            )
        return env_val, f"env:{token_env}", False

    if not generate_if_missing:
        raise ValueError(
            f"No authentication token found in {token_env} or --token-file, and --no-generate-token was set."
        )

    tok = generate_token(32)
    if write_token_file is not None:
        _write_token_file(write_token_file, tok)
    return tok, "generated", True


def build_headless_app(
    *,
    host: str = "127.0.0.1",
    name: str | None = None,
    project: Path | None = None,
    projects_root: Path | None = None,
    token: str | None = None,
    token_source: str = "generated",
    require_auth: bool = True,
    allowed_hosts: tuple[str, ...] = (),
    allowed_origins: tuple[str, ...] = (),
    serve_ui: bool = False,
    allow_fs_browse: bool = True,
    fs_root: Path | None = None,
    tls_enabled: bool = False,
) -> FastAPI:
    """Create a hardened FastAPI app configured for headless FIT server deployment."""
    resolved_proj = project.expanduser().resolve() if project is not None else None
    resolved_root = (
        projects_root.expanduser().resolve()
        if projects_root is not None
        else (
            resolved_proj.parent
            if resolved_proj is not None
            else (Path.cwd() / "projects").resolve()
        )
    )
    sec = ServerSecurityConfig(
        mode="headless",
        server_name=(name or "").strip() or socket.gethostname() or "FIT Server",
        bind_host=host,
        auth_token=token if require_auth else None,
        require_auth=require_auth,
        token_source=token_source if require_auth else "none",
        allowed_hosts=tuple(allowed_hosts),
        allowed_origins=tuple(allowed_origins),
        serve_ui=serve_ui,
        allow_fs_browse=allow_fs_browse,
        fs_root=fs_root,
        tls_enabled=tls_enabled,
    )
    return create_app(
        project_dir=resolved_proj,
        projects_root=resolved_root,
        security=sec,
    )


def _install_log_redactor(tokens: list[str]) -> None:
    if not tokens:
        return
    flt = SecretRedactingFilter(lambda: tokens)
    for name in ("", "uvicorn", "uvicorn.access", "uvicorn.error", "httpx", "fit"):
        logging.getLogger(name).addFilter(flt)


@cli.command()
def serve(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind address (default 127.0.0.1 for SSH port forwarding)."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="TCP listen port."),
    ] = 8420,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Human-friendly server label shown in FIT Studio."),
    ] = None,
    project: Annotated[
        Path | None,
        typer.Option("--project", "-p", help="Optional initial active FIT project directory."),
    ] = None,
    projects_root: Annotated[
        Path | None,
        typer.Option("--projects-root", help="Root folder containing FIT projects on this node."),
    ] = None,
    token_env: Annotated[
        str,
        typer.Option("--token-env", help="Environment variable holding the bearer token."),
    ] = "FIT_SERVER_TOKEN",
    token_file: Annotated[
        Path | None,
        typer.Option("--token-file", help="Read bearer token from a restricted file."),
    ] = None,
    write_token_file: Annotated[
        Path | None,
        typer.Option("--write-token-file", help="Write an auto-generated token to a 0600 file."),
    ] = None,
    generate_token_flag: Annotated[
        bool,
        typer.Option(
            "--generate-token/--no-generate-token",
            help="Auto-generate a strong token when neither env nor --token-file is set.",
        ),
    ] = True,
    no_auth: Annotated[
        bool,
        typer.Option(
            "--no-auth",
            help="Disable authentication (STRICTLY loopback-only; rejected on non-loopback hosts).",
        ),
    ] = False,
    ssl_certfile: Annotated[
        Path | None,
        typer.Option("--ssl-certfile", help="PEM TLS certificate file for direct HTTPS/WSS."),
    ] = None,
    ssl_keyfile: Annotated[
        Path | None,
        typer.Option("--ssl-keyfile", help="PEM TLS private key file for direct HTTPS/WSS."),
    ] = None,
    allow_insecure_http: Annotated[
        bool,
        typer.Option(
            "--allow-insecure-http",
            help="Allow non-loopback HTTP without native TLS (only when behind a TLS reverse proxy).",
        ),
    ] = False,
    allowed_host: Annotated[
        list[str] | None,
        typer.Option(
            "--allowed-host", help="Repeatable allowed HTTP Host hostname (DNS rebinding guard)."
        ),
    ] = None,
    cors_origin: Annotated[
        list[str] | None,
        typer.Option("--cors-origin", help="Repeatable allowed browser Origin URL."),
    ] = None,
    serve_ui: Annotated[
        bool,
        typer.Option(
            "--serve-ui/--no-serve-ui", help="Also serve the built web UI from this server."
        ),
    ] = False,
    disable_fs_browse: Annotated[
        bool,
        typer.Option(
            "--disable-fs-browse", help="Disable /api/fs/* directory browsing on this server."
        ),
    ] = False,
    fs_root: Annotated[
        Path | None,
        typer.Option("--fs-root", help="Restrict /api/fs/browse to paths under this directory."),
    ] = None,
    quiet_token: Annotated[
        bool,
        typer.Option("--quiet-token", help="Do not print an auto-generated token to stderr."),
    ] = False,
    log_level: Annotated[
        str,
        typer.Option("--log-level", help="Uvicorn log level (info, warning, error, debug)."),
    ] = "info",
) -> None:
    """Start a headless FIT server node for trusted single-owner remote compute."""
    if bool(ssl_certfile) != bool(ssl_keyfile):
        raise ValueError("Provide both --ssl-certfile and --ssl-keyfile to enable native HTTPS.")
    tls_enabled = bool(ssl_certfile and ssl_keyfile)
    if ssl_certfile and not ssl_certfile.expanduser().is_file():
        raise FileNotFoundError(f"TLS certificate not found: {ssl_certfile}")
    if ssl_keyfile and not ssl_keyfile.expanduser().is_file():
        raise FileNotFoundError(f"TLS private key not found: {ssl_keyfile}")

    if not is_loopback_host(host) and not tls_enabled and not allow_insecure_http:
        raise ValueError(
            f"Refusing to start plaintext HTTP on non-loopback address {host!r}. "
            "Prefer default --host 127.0.0.1 with an SSH tunnel, pass --ssl-certfile/--ssl-keyfile "
            "for native HTTPS, or pass --allow-insecure-http ONLY behind a trusted TLS reverse proxy."
        )

    token, token_source, was_generated = resolve_headless_token(
        host=host,
        token_env=token_env,
        token_file=token_file,
        write_token_file=write_token_file,
        generate_if_missing=generate_token_flag,
        no_auth=no_auth,
    )

    app_instance = build_headless_app(
        host=host,
        name=name,
        project=project,
        projects_root=projects_root,
        token=token,
        token_source=token_source,
        require_auth=not no_auth,
        allowed_hosts=tuple(allowed_host or ()),
        allowed_origins=tuple(cors_origin or ()),
        serve_ui=serve_ui,
        allow_fs_browse=not disable_fs_browse,
        fs_root=fs_root,
        tls_enabled=tls_enabled,
    )

    if token:
        _install_log_redactor([token])

    scheme = "https" if tls_enabled else "http"
    bind_url = f"{scheme}://{host}:{port}"
    typer.echo(f"FIT Headless Server: {app_instance.state.fit.security.server_name}", err=True)
    typer.echo(f"  Listen URL    : {bind_url}", err=True)
    typer.echo(f"  Projects root : {app_instance.state.fit.projects_root}", err=True)
    typer.echo(
        f"  Auth          : {'disabled (loopback-only)' if no_auth else f'Bearer token ({token_source}, {token_fingerprint(token)})'}",
        err=True,
    )
    if is_loopback_host(host):
        typer.echo(
            f"  SSH tunnel    : ssh -N -L {port + 1}:127.0.0.1:{port} <user>@<this-host>",
            err=True,
        )
    elif not tls_enabled:
        typer.echo(
            "  WARNING       : Plaintext HTTP on non-loopback interface; terminate TLS at your reverse proxy.",
            err=True,
        )
    if was_generated and token and not quiet_token:
        typer.echo(
            "  Generated bearer token (printed once, never logged or put in URLs):", err=True
        )
        typer.echo(f"    {token}", err=True)
    if write_token_file is not None and token:
        typer.echo(f"  Token file    : {write_token_file.expanduser().resolve()}", err=True)

    uvicorn_kwargs: dict[str, object] = {
        "host": host,
        "port": port,
        "log_level": log_level,
    }
    if tls_enabled and ssl_certfile and ssl_keyfile:
        uvicorn_kwargs["ssl_certfile"] = str(ssl_certfile.expanduser().resolve())
        uvicorn_kwargs["ssl_keyfile"] = str(ssl_keyfile.expanduser().resolve())

    uvicorn.run(app_instance, **uvicorn_kwargs)  # type: ignore[arg-type]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        cli(prog_name="fit-server")
    except (ValueError, FileNotFoundError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()


__all__ = ["build_headless_app", "cli", "main", "resolve_headless_token", "serve"]
