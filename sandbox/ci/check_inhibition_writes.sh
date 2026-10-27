#!/usr/bin/env sh
# CI static rule: only L0Handle.set_inhibition may assign `.inhibition =`.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SANDBOX_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

HITS=$(find "$SANDBOX_DIR" -name '*.py' -type f ! -path "$SANDBOX_DIR/tests/*" ! -path "$SANDBOX_DIR/vendor/*" -exec grep -HnE '\.inhibition[[:space:]]*=' {} + 2>/dev/null || true)
BAD=$(printf '%s\n' "$HITS" | grep -v "$SANDBOX_DIR/l0_handle.py:" | grep -v '^$' || true)

if [ -n "$BAD" ]; then
  echo "ILLEGAL_INHIBITION_WRITE" >&2
  echo "$BAD" >&2
  exit 1
fi

COUNT_IN=$(printf '%s\n' "$HITS" | grep -c "$SANDBOX_DIR/l0_handle.py:" || true)
if [ "$COUNT_IN" -ne 1 ]; then
  echo "ILLEGAL_INHIBITION_WRITE: expected exactly one assignment in l0_handle.py, got $COUNT_IN" >&2
  exit 1
fi

echo "OK: only L0Handle.set_inhibition assigns .inhibition"
