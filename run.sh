#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* || "$(uname -s)" == CYGWIN* || "${OS:-}" == "Windows_NT" ]]; then
  BIN="$ROOT_DIR/target/release/cardioquant.exe"
  VENV_PY="$ROOT_DIR/.venv/Scripts/python.exe"
else
  BIN="$ROOT_DIR/target/release/cardioquant"
  VENV_PY="$ROOT_DIR/.venv/bin/python"
fi

BUNDLE_DIR="$ROOT_DIR/artifacts/pretrained"
SAFETENSORS_PATH="$BUNDLE_DIR/ventricular_short_axis_3label/models/model.safetensors"
PT_PATH="$BUNDLE_DIR/ventricular_short_axis_3label/models/model.pt"

find_python() {
  if [[ -x "$VENV_PY" ]]; then
    echo "$VENV_PY"
  elif command -v python3 >/dev/null 2>&1; then
    echo "python3"
  elif command -v python >/dev/null 2>&1; then
    echo "python"
  else
    return 1
  fi
}

ensure_binary() {
  if [[ ! -x "$BIN" ]]; then
    echo "[cardioquant] Building release binary..."
    cargo build --release
  fi
}

ensure_weights() {
  if [[ -f "$SAFETENSORS_PATH" ]]; then
    return 0
  fi
  echo "[cardioquant] Weights not found at $SAFETENSORS_PATH. Preparing MONAI bundle..."
  local py
  if ! py="$(find_python)"; then
    echo "Error: Python is required once to download/export MONAI bundle weights." >&2
    exit 1
  fi
  if [[ ! -f "$PT_PATH" ]]; then
    "$py" scripts/download_model.py --bundle-dir "$BUNDLE_DIR"
  fi
  "$py" scripts/export_weights.py --bundle-dir "$BUNDLE_DIR"
}

usage() {
  cat <<'EOF'
CardioQuant-RS unified runner (research-use only)

Usage:
  ./run.sh setup                         Download/export MONAI weights and build Rust release binary
  ./run.sh build                         Build Rust release binary (cargo build --release)
  ./run.sh test                          Run clippy (-D warnings) and release tests
  ./run.sh ui [port]                     Start the native Rust Web UI (default port: 8080)
  ./run.sh report [ed] [es] [id]         Run ED/ES report (defaults to synthetic example)
  ./run.sh report-4d <4d.nii.gz> [id]    Run full-cycle 4D cine analysis and V(t) curve
  ./run.sh evaluate [args...]            Run ACDC evaluation via cardioquant evaluate
  ./run.sh infer [args...]               Forward directly to cardioquant infer
  ./run.sh quantify [args...]            Forward directly to cardioquant quantify
  ./run.sh manifest [args...]            Forward directly to cardioquant manifest
EOF
}

CMD="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$CMD" in
  setup)
    ensure_weights
    echo "[cardioquant] Building release binary..."
    cargo build --release
    echo "[cardioquant] Setup complete: $BIN"
    ;;
  build)
    cargo build --release
    ;;
  test)
    cargo clippy --all-targets -- -D warnings
    cargo test --release
    if [[ -x "$VENV_PY" ]]; then
      "$VENV_PY" -m pytest -q
    fi
    ;;
  ui|serve)
    ensure_weights
    ensure_binary
    PORT="${1:-8080}"
    exec "$BIN" serve --host 127.0.0.1 --port "$PORT"
    ;;
  report)
    ensure_weights
    ensure_binary
    ED="${1:-examples/synthetic_study/patient_syn_ed.nii.gz}"
    ES="${2:-examples/synthetic_study/patient_syn_es.nii.gz}"
    PID="${3:-study_001}"
    exec "$BIN" report --ed "$ED" --es "$ES" --patient-id "$PID" --output-dir "outputs/report_${PID}"
    ;;
  report-4d)
    ensure_weights
    ensure_binary
    if [[ $# -lt 1 ]]; then
      echo "Usage: ./run.sh report-4d <4d_nifti.nii.gz> [patient_id]" >&2
      exit 1
    fi
    CINE="$1"
    PID="${2:-study_4d}"
    exec "$BIN" report-4d --cine-4d "$CINE" --patient-id "$PID" --output-dir "outputs/report4d_${PID}"
    ;;
  infer|quantify|evaluate|manifest)
    ensure_weights
    ensure_binary
    exec "$BIN" "$CMD" "$@"
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown command: $CMD" >&2
    usage
    exit 1
    ;;
esac
