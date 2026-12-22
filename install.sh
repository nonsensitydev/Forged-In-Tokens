#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/nonsensitydev/Forged-In-Tokens.git"
DEFAULT_INSTALL_DIR="${FIT_INSTALL_DIR:-$HOME/Forged-In-Tokens}"

BACKEND=""
HEADLESS=0
INSTALL_DESKTOP=0
INSTALL_BLACKWELL=0
NO_LINK=0
INSTALL_DIR=""

usage() {
  cat <<'EOF'
Forged In Tokens (FIT) — Linux / macOS Installer

Usage:
  ./install.sh [options]
  curl -fsSL https://raw.githubusercontent.com/nonsensitydev/Forged-In-Tokens/main/install.sh | bash -s -- [options]

Options:
  --cpu                 Install CPU-only PyTorch (no CUDA)
  --cuda <channel>      PyTorch CUDA wheel channel: cu126, cu128, or cu130
                        (default: auto-detected via nvidia-smi)
  --headless            Skip Node.js / Studio UI build (for remote fit-server nodes)
  --desktop             Install optional desktop window extra (pywebview)
  --blackwell           Install optional Blackwell/quantized extras (liger-kernel, torchao, bitsandbytes)
  --dir <path>          Clone/install directory when run outside a FIT repo
                        (default: $HOME/Forged-In-Tokens or $FIT_INSTALL_DIR)
  --no-link             Skip creating ~/.local/bin/{fit,fit-server} symlinks
  -h, --help            Show this help message and exit
EOF
}

log() { printf '\n==> %s\n' "$1"; }
warn() { printf 'WARNING: %s\n' "$1" >&2; }
die() { printf 'ERROR: %s\n' "$1" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --cpu)
      BACKEND="cpu"
      shift
      ;;
    --cuda)
      [ $# -ge 2 ] || die "--cuda requires one of: cu126, cu128, cu130"
      case "$2" in
        cu126|cu128|cu130) BACKEND="$2" ;;
        *) die "Unsupported CUDA channel '$2'. Choose cu126, cu128, or cu130." ;;
      esac
      shift 2
      ;;
    --cuda=*)
      val="${1#*=}"
      case "$val" in
        cu126|cu128|cu130) BACKEND="$val" ;;
        *) die "Unsupported CUDA channel '$val'. Choose cu126, cu128, or cu130." ;;
      esac
      shift
      ;;
    --headless)
      HEADLESS=1
      shift
      ;;
    --desktop)
      INSTALL_DESKTOP=1
      shift
      ;;
    --blackwell)
      INSTALL_BLACKWELL=1
      shift
      ;;
    --dir)
      [ $# -ge 2 ] || die "--dir requires a directory path"
      INSTALL_DIR="$2"
      shift 2
      ;;
    --dir=*)
      INSTALL_DIR="${1#*=}"
      shift
      ;;
    --no-link)
      NO_LINK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: $1 (run with --help for usage)"
      ;;
  esac
done

is_fit_repo() {
  local dir="$1"
  [ -f "$dir/pyproject.toml" ] && grep -q 'name = "forged-in-tokens"' "$dir/pyproject.toml"
}

resolve_repo_dir() {
  local script_path="${BASH_SOURCE[0]:-}"
  if [ -n "$script_path" ] && [ -f "$script_path" ]; then
    local script_dir
    script_dir="$(cd "$(dirname "$script_path")" && pwd)"
    if is_fit_repo "$script_dir"; then
      printf '%s\n' "$script_dir"
      return 0
    fi
  fi
  if is_fit_repo "$PWD"; then
    printf '%s\n' "$PWD"
    return 0
  fi

  local target="${INSTALL_DIR:-$DEFAULT_INSTALL_DIR}"
  command -v git >/dev/null 2>&1 || die "git is required to clone FIT. Install git and re-run."
  if [ -d "$target/.git" ] && is_fit_repo "$target"; then
    log "Updating existing FIT clone at $target"
    git -C "$target" pull --ff-only || warn "Could not fast-forward $target; continuing with existing checkout."
  elif [ -e "$target" ] && [ -n "$(ls -A "$target" 2>/dev/null || true)" ]; then
    die "Target directory $target already exists and is not a FIT clone. Pass --dir <path>."
  else
    log "Cloning Forged In Tokens into $target"
    mkdir -p "$(dirname "$target")"
    git clone "$REPO_URL" "$target"
  fi
  printf '%s\n' "$(cd "$target" && pwd)"
}

ensure_uv() {
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  if command -v uv >/dev/null 2>&1; then
    return 0
  fi
  log "Installing uv (Python package manager)"
  command -v curl >/dev/null 2>&1 || die "curl is required to install uv. Install curl or uv first."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  command -v uv >/dev/null 2>&1 || die "uv installation finished but 'uv' was not found on PATH."
}

detect_backend() {
  if [ -n "$BACKEND" ]; then
    printf '%s\n' "$BACKEND"
    return 0
  fi
  local os_name
  os_name="$(uname -s 2>/dev/null || echo Linux)"
  if [ "$os_name" = "Darwin" ]; then
    printf '%s\n' "darwin"
    return 0
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local smi_out cuda_ver major minor
    smi_out="$(nvidia-smi 2>/dev/null || true)"
    cuda_ver="$(printf '%s\n' "$smi_out" | sed -n 's/.*CUDA Version:[[:space:]]*\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
    if [ -n "$cuda_ver" ]; then
      major="${cuda_ver%%.*}"
      minor="${cuda_ver#*.}"
      if [ "$major" -ge 13 ]; then
        printf '%s\n' "cu130"
        return 0
      elif [ "$major" -eq 12 ] && [ "$minor" -ge 8 ]; then
        printf '%s\n' "cu128"
        return 0
      elif [ "$major" -eq 12 ] && [ "$minor" -ge 6 ]; then
        printf '%s\n' "cu126"
        return 0
      else
        warn "Detected NVIDIA driver CUDA $cuda_ver (< 12.6). Falling back to CPU PyTorch (pass --cuda cu126/cu128/cu130 to override)."
        printf '%s\n' "cpu"
        return 0
      fi
    fi
  fi
  printf '%s\n' "cpu"
}

FIT_DIR="$(resolve_repo_dir)"
cd "$FIT_DIR"
log "Installing Forged In Tokens in $FIT_DIR"

ensure_uv
SELECTED_BACKEND="$(detect_backend)"
log "PyTorch backend: $SELECTED_BACKEND"

if [ "$SELECTED_BACKEND" = "cu130" ] || [ "$SELECTED_BACKEND" = "darwin" ]; then
  sync_args=(--locked --python 3.12 --no-dev)
  [ "$INSTALL_DESKTOP" -eq 1 ] && sync_args+=(--extra desktop)
  [ "$INSTALL_BLACKWELL" -eq 1 ] && sync_args+=(--extra blackwell)
  log "Syncing Python 3.12 environment (uv sync ${sync_args[*]})"
  uv sync "${sync_args[@]}"
else
  log "Creating Python 3.12 virtual environment (.venv)"
  uv venv --python 3.12 --allow-existing .venv
  log "Installing PyTorch ($SELECTED_BACKEND) from PyTorch wheel index"
  uv pip install --python .venv/bin/python \
    --index-url "https://download.pytorch.org/whl/$SELECTED_BACKEND" \
    --extra-index-url https://pypi.org/simple \
    "torch>=2.7"
  extras=""
  if [ "$INSTALL_DESKTOP" -eq 1 ] && [ "$INSTALL_BLACKWELL" -eq 1 ]; then
    extras="[desktop,blackwell]"
  elif [ "$INSTALL_DESKTOP" -eq 1 ]; then
    extras="[desktop]"
  elif [ "$INSTALL_BLACKWELL" -eq 1 ]; then
    extras="[blackwell]"
  fi
  log "Installing FIT package and dependencies (-e .${extras})"
  uv pip install --python .venv/bin/python -e ".${extras}"
fi

if [ "$HEADLESS" -eq 0 ]; then
  if command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1; then
    node_major="$(node -p 'Number(process.versions.node.split(".")[0])' 2>/dev/null || echo 0)"
    if [ "$node_major" -ge 20 ]; then
      log "Building Studio UI (Node.js v$(node -p 'process.versions.node'))"
      (
        cd "$FIT_DIR/ui"
        npm ci || npm install
        npm run build
      )
    else
      warn "Node.js 20+ is required to build the Studio UI (found v$(node -v 2>/dev/null || echo unknown))."
      warn "Install Node.js 20+ and run: cd \"$FIT_DIR/ui\" && npm ci && npm run build"
    fi
  else
    warn "Node.js / npm not found. Skipping Studio UI build."
    warn "Install Node.js 20+ (e.g. via https://nodejs.org or nvm) and run:"
    warn "  cd \"$FIT_DIR/ui\" && npm ci && npm run build"
  fi
else
  log "Headless mode: skipping Studio UI build"
fi

if [ "$NO_LINK" -eq 0 ]; then
  bin_dir="$HOME/.local/bin"
  mkdir -p "$bin_dir"
  for cmd in fit fit-server; do
    src_bin="$FIT_DIR/.venv/bin/$cmd"
    dst_bin="$bin_dir/$cmd"
    if [ -x "$src_bin" ]; then
      if [ ! -e "$dst_bin" ] && [ ! -L "$dst_bin" ]; then
        ln -s "$src_bin" "$dst_bin"
      elif [ -L "$dst_bin" ]; then
        current_target="$(readlink "$dst_bin" || true)"
        case "$current_target" in
          */.venv/bin/fit|*/.venv/bin/fit-server)
            ln -sf "$src_bin" "$dst_bin"
            ;;
          *)
            warn "Skipping $dst_bin (already linked to $current_target)."
            ;;
        esac
      else
        warn "Skipping $dst_bin (file already exists)."
      fi
    fi
  done
  case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *) warn "$bin_dir is not on your PATH. Add: export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
  esac
fi

log "Running smoke check"
"$FIT_DIR/.venv/bin/fit" --help >/dev/null
"$FIT_DIR/.venv/bin/fit" hardware --device cpu || warn "Hardware probe returned non-zero (continuing)."

chmod +x "$FIT_DIR/open-fit-studio.sh" 2>/dev/null || true

printf '\nForged In Tokens installed successfully in %s\n\n' "$FIT_DIR"
printf 'Next steps:\n'
if [ "$HEADLESS" -eq 0 ] && [ -f "$FIT_DIR/ui/dist/index.html" ]; then
  printf '  Launch Studio UI:       %s/open-fit-studio.sh\n' "$FIT_DIR"
  printf '  (or from anywhere):     fit studio\n'
else
  printf '  Launch Studio UI:       fit studio  (build ui/dist first if skipped)\n'
fi
printf '  Start headless server:  fit-server --projects-root "$HOME/FIT_Projects"\n'
printf '  CLI help:               fit --help\n'
