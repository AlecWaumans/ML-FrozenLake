#!/usr/bin/env bash
set -euo pipefail

# -------- 0) Python selection: avoid 3.13 (torch incompatible) --------
choose_python() {
  for BIN in python3.11 python3.12 python3.10 python3; do
    if command -v "$BIN" >/dev/null 2>&1; then
      VER=$("$BIN" -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
      # Reject Python 3.13 until torch has wheels
      if [ "$VER" = "3.13" ]; then
        continue
      fi
      echo "$BIN"
      return 0
    fi
  done
  echo "No compatible Python interpreter found (3.10–3.12)." >&2
  echo "Install Python 3.11 (Homebrew: brew install python@3.11) then re-run." >&2
  exit 1
}
PYBIN=$(choose_python)
echo ">>> Using $($PYBIN -V)"

# -------- 1) venv --------
echo ">>> Creating Python virtual environment (.venv) ..."
$PYBIN -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo ">>> Upgrading pip ..."
python -m pip install --upgrade pip

# -------- 2) Install requirements (without torch) --------
REQ="requirements.txt"
if [ ! -f "$REQ" ]; then
  echo "requirements.txt not found in $(pwd)" >&2
  exit 1
fi

# Remove torch from the file to install it properly per platform
TMPREQ="$(mktemp)"
grep -viE '^\s*torch([<>=].*)?$' "$REQ" > "$TMPREQ" || true

echo ">>> Installing base requirements from $REQ (without torch) ..."
python -m pip install -r "$TMPREQ"

# -------- 3) Platform-appropriate torch installation for macOS --------
echo ">>> Installing torch ..."
OS=$(uname -s)
ARCH=$(uname -m)

# Default: CPU only (stable and simple).
# On Apple Silicon (arm64), MPS API is included in standard wheels.
if [ "$OS" = "Darwin" ]; then
  if [ "$ARCH" = "arm64" ]; then
    # Mac Apple Silicon (M1/M2/M3)
    python -m pip install torch torchvision torchaudio
  else
    # Mac Intel
    python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
  fi
else
  # Other OS (fallback)
  python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# -------- 4) Run a validation script --------
# Your screenshot shows .py files in "Model/". Prefer dql, fallback to q.
if [ -f "frozen_lake_dql.py" ]; then
  TARGET="frozen_lake_dql.py"
elif [ -f "Model/frozen_lake_dql.py" ]; then
  TARGET="Model/frozen_lake_dql.py"
elif [ -f "frozen_lake_q.py" ]; then
  TARGET="frozen_lake_q.py"
elif [ -f "Model/frozen_lake_q.py" ]; then
  TARGET="Model/frozen_lake_q.py"
else
  echo "No validation script found (frozen_lake_dql.py or frozen_lake_q.py)." >&2
  exit 1
fi

echo ">>> Running validation: $TARGET ..."
python "$TARGET"
