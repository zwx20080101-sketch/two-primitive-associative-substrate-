#!/usr/bin/env sh
# 本机 Windows/WSL 受限时，可用 PowerShell 独立验证：
#   Get-FileHash -Algorithm SHA256 sandbox/vendor/synapse_net_v3.py
#   预期 full = 085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f
# CI guard: the vendored L0 substrate must match the pinned full sha256.
# Optional override: sandbox/ci/code_hash.constant (single line, full sha256).
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SANDBOX_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
VENDOR="$SANDBOX_DIR/vendor/synapse_net_v3.py"

# Full sha256 of the approved v3 file (prefix 085be73a06f0694c is the registry id).
EXPECTED="085be73a06f0694cc039bf7d1e572f71265965cfb95b4625f0af2c67d6933e4f"

if [ -f "$SCRIPT_DIR/code_hash.constant" ]; then
  EXPECTED=$(tr -d '[:space:]' < "$SCRIPT_DIR/code_hash.constant")
fi

if [ ! -f "$VENDOR" ]; then
  echo "CODE_HASH_MISMATCH: missing $VENDOR" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL=$(sha256sum "$VENDOR" | awk '{print $1}')
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL=$(shasum -a 256 "$VENDOR" | awk '{print $1}')
else
  echo "CODE_HASH_MISMATCH: no sha256sum or shasum available" >&2
  exit 1
fi

if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "CODE_HASH_MISMATCH" >&2
  echo "  expected: $EXPECTED" >&2
  echo "  actual:   $ACTUAL" >&2
  exit 1
fi

echo "OK: $ACTUAL"
