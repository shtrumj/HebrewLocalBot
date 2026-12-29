#!/usr/bin/env bash
# Bootstrap HebrewLocalBot: prereqs → deps → BlueTTS → graphify → .env → server
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

RED=$'\033[0;31m'
GREEN=$'\033[0;32m'
YELLOW=$'\033[0;33m'
CYAN=$'\033[0;36m'
NC=$'\033[0m'

log()  { printf '%s[%s]%s %s\n' "$CYAN" "startup" "$NC" "$*"; }
ok()   { printf '%s[%s]%s %s\n' "$GREEN" "ok" "$NC" "$*"; }
warn() { printf '%s[%s]%s %s\n' "$YELLOW" "warn" "$NC" "$*"; }
fail() { printf '%s[%s]%s %s\n' "$RED" "fail" "$NC" "$*"; exit 1; }

SKIP_BLUETTS=0
SKIP_GRAPHIFY=0
SKIP_SERVER=0
FORCE_GRAPHIFY_BUILD=0

usage() {
  cat <<'EOF'
Usage: ./startup.sh [options]

  --skip-bluetts       Do not clone/download BlueTTS
  --skip-graphify      Do not install / build graphify
  --skip-server        Only prepare environment; do not start uvicorn
  --graphify-build     Run a full graphify build after install
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-bluetts) SKIP_BLUETTS=1 ;;
    --skip-graphify) SKIP_GRAPHIFY=1 ;;
    --skip-server) SKIP_SERVER=1 ;;
    --graphify-build) FORCE_GRAPHIFY_BUILD=1 ;;
    -h|--help) usage; exit 0 ;;
    *) fail "unknown option: $1" ;;
  esac
  shift
done

require_cmd() {
  local name="$1"
  local install_hint="${2:-}"
  if command -v "$name" >/dev/null 2>&1; then
    ok "found $name: $(command -v "$name")"
    return 0
  fi
  if [[ -n "$install_hint" ]]; then
    warn "missing $name — trying: $install_hint"
    eval "$install_hint"
  fi
  command -v "$name" >/dev/null 2>&1 || fail "required command not found: $name"
  ok "installed $name: $(command -v "$name")"
}

log "checking prerequisites"

# macOS / Apple Silicon is recommended for MLX + BlueTTS
if [[ "$(uname -s)" != "Darwin" ]]; then
  warn "non-macOS host detected; MLX Whisper / BlueTTS may be unavailable"
fi

require_cmd python3
PYTHON_VERSION="$(python3 -c 'import sys; print("%d.%d"%sys.version_info[:2])')"
python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,12) else 1)' \
  || fail "Python 3.12+ required (found $PYTHON_VERSION)"
ok "python $PYTHON_VERSION"

if ! command -v brew >/dev/null 2>&1; then
  warn "Homebrew not found (optional on Linux)"
else
  ok "found brew"
fi

require_cmd git "xcode-select --install 2>/dev/null || true"
require_cmd curl
require_cmd uv 'curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"'

# Ensure uv is on PATH for this shell (fresh install)
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:$PATH"
command -v uv >/dev/null 2>&1 || fail "uv still missing after install attempt"

# ffmpeg helps with some PBX recording formats
if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    warn "ffmpeg missing — installing via brew"
    brew install ffmpeg
  else
    warn "ffmpeg missing — convert exotic Asterisk formats manually if needed"
  fi
else
  ok "found ffmpeg"
fi

log "preparing virtualenv"
if [[ ! -d "$ROOT/venv" ]]; then
  python3 -m venv "$ROOT/venv"
  ok "created venv"
else
  ok "venv exists"
fi
# shellcheck disable=SC1091
source "$ROOT/venv/bin/activate"
python -m pip install --upgrade pip wheel >/dev/null
python -m pip install -r "$ROOT/requirements.txt"
ok "python dependencies installed"

log "configuring credentials + .env"
if [[ ! -f "$ROOT/credentials.json" ]]; then
  cp "$ROOT/credentials.example.json" "$ROOT/credentials.json"
  ok "created credentials.json from example"
else
  ok "credentials.json present"
fi

if [[ ! -f "$ROOT/.env" ]]; then
  cp "$ROOT/.env.example" "$ROOT/.env"
  ok "created .env from .env.example (PBX default 15.21.17.199)"
  warn "edit .env and set ASTERISK_AMI_SECRET / API keys before production use"
else
  ok ".env present"
fi

# Export .env into this shell (does not override existing exports)
set -a
# shellcheck disable=SC1091
source "$ROOT/.env"
set +a

mkdir -p "$ROOT/data/recordings" "$ROOT/vendor" "$ROOT/graphify-out"
ok "data/recordings ready for Asterisk drops"

if [[ "$SKIP_BLUETTS" -eq 0 ]]; then
  log "checking BlueTTS V3"
  BLUETTS_DIR="$ROOT/vendor/BlueTTS"
  if [[ ! -d "$BLUETTS_DIR/.git" ]]; then
    git clone --depth 1 https://github.com/maxmelichov/BlueTTS.git "$BLUETTS_DIR"
    ok "cloned BlueTTS"
  else
    ok "BlueTTS repo present"
  fi
  pushd "$BLUETTS_DIR" >/dev/null
  uv sync
  uv sync --extra server
  if [[ ! -d bluev3_onnx/onnx ]]; then
    log "downloading BlueV3 ONNX bundle (1–2 GB)…"
    uv run python -c "from huggingface_hub import snapshot_download as d; d('notmax123/BlueV3-onnx', allow_patterns=['onnx/*', 'voices/*', 'frontend/*'], local_dir='bluev3_onnx')"
  else
    ok "BlueV3 ONNX bundle present"
  fi
  uv pip install --no-index --find-links ./bluev3_onnx/frontend polyg2p==0.1.0 || true
  uv pip install hebrew-num2words || true
  popd >/dev/null
  ok "BlueTTS ready"
else
  warn "skipping BlueTTS setup"
fi

if [[ "$SKIP_GRAPHIFY" -eq 0 ]]; then
  log "installing graphify"
  if command -v uv >/dev/null 2>&1; then
    uv tool install --upgrade graphifyy -q || uv pip install --python "$ROOT/venv/bin/python" graphifyy
  else
    python -m pip install -q graphifyy || python -m pip install -q graphifyy --break-system-packages
  fi
  # Resolve interpreter the same way the graphify skill does
  PYTHON_G=""
  if command -v uv >/dev/null 2>&1; then
    PYTHON_G="$(uv tool run --from graphifyy python -c 'import sys; print(sys.executable)' 2>/dev/null || true)"
  fi
  if [[ -z "$PYTHON_G" ]]; then
    PYTHON_G="$ROOT/venv/bin/python"
  fi
  "$PYTHON_G" -c "import graphify" >/dev/null 2>&1 || fail "graphify import failed"
  mkdir -p "$ROOT/graphify-out"
  "$PYTHON_G" -c "import sys; open('graphify-out/.graphify_python','w',encoding='utf-8').write(sys.executable)"
  echo "$ROOT" > "$ROOT/graphify-out/.graphify_root"
  ok "graphify installed ($PYTHON_G)"

  if [[ "$FORCE_GRAPHIFY_BUILD" -eq 1 || "${GRAPHIFY_AUTO_BUILD:-0}" == "1" ]]; then
    log "building project knowledge graph with graphify"
    if command -v graphify >/dev/null 2>&1; then
      graphify "$ROOT" --no-viz || warn "graphify build returned non-zero"
    else
      warn "graphify CLI not on PATH; skip auto-build (install via: uv tool install graphifyy)"
    fi
  fi
else
  warn "skipping graphify"
fi

log "Asterisk PBX target: ${ASTERISK_HOST:-15.21.17.199}:${ASTERISK_AMI_PORT:-5038}"
if [[ "${ASTERISK_ENABLED:-1}" == "1" ]]; then
  if [[ -z "${ASTERISK_AMI_SECRET:-}" || "${ASTERISK_AMI_SECRET}" == "changeme" ]]; then
    warn "ASTERISK_AMI_SECRET is unset/default — AMI login will fail until you set it in .env"
  fi
  # Soft connectivity probe (does not require valid secret)
  if command -v nc >/dev/null 2>&1; then
    if nc -z -w 2 "${ASTERISK_HOST:-15.21.17.199}" "${ASTERISK_AMI_PORT:-5038}" 2>/dev/null; then
      ok "PBX AMI port reachable"
    else
      warn "cannot reach ${ASTERISK_HOST:-15.21.17.199}:${ASTERISK_AMI_PORT:-5038} — check VPN/firewall/manager.conf"
    fi
  fi
fi

export WHISPER_TTS_ENGINE="${WHISPER_TTS_ENGINE:-blue}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$SKIP_SERVER" -eq 1 ]]; then
  ok "environment ready (server not started)"
  exit 0
fi

PORT_TO_BIND="${PORT:-8000}"
HOST_TO_BIND="${HOST:-0.0.0.0}"
if python -c "from server.server_restart import port_is_open; import os, sys; sys.exit(0 if port_is_open(os.environ.get('HOST', '0.0.0.0'), int(os.environ.get('PORT', '8000'))) else 1)"; then
  holder="$(lsof -nP -iTCP:"${PORT_TO_BIND}" -sTCP:LISTEN -t 2>/dev/null | head -n 1 || true)"
  if [[ -n "$holder" ]]; then
    fail "port ${PORT_TO_BIND} is already in use by pid ${holder}. HebrewLocalBot is already running."
  fi
  fail "port ${PORT_TO_BIND} is already in use. HebrewLocalBot is already running."
fi

log "starting HebrewLocalBot server on ${HOST_TO_BIND}:${PORT_TO_BIND}"
exec python -m server.app
