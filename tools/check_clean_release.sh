#!/usr/bin/env bash
# Generic release-hygiene, relocatability, and dataset integrity audit.
# Checks all text files, build scripts, manifests, AND strings inside binary
# checkpoint/dataset headers for absolute paths, personal emails, cloud URIs,
# IPv4 addresses, stray VCS dirs, and SHA-256 integrity.
# Optional: pass EXTRA_DENY_REGEX="..." in the environment for additional checks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Generic non-identifying hygiene patterns (no private/internal literals stored here).
GENERIC_URI_PATTERN='([/]home/|[/]Users/|C:\\Users\\|gs://|s3://|az://)'
GENERIC_EMAIL_PATTERN='[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
GENERIC_IPV4_PATTERN='(^|[^0-9.])([0-9]{1,3}\.){3}[0-9]{1,3}([^0-9.]|$)'
GENERIC_TMP_PATTERN='(^| )[/]tmp/'

hits=0

echo "=== [1/4] Scanning text files, sources, docs, and manifests ==="
while IFS= read -r -d '' f; do
    if [ "$f" = "./tools/check_clean_release.sh" ]; then
        continue
    fi
    if grep -niE "$GENERIC_URI_PATTERN" "$f"; then
        echo "  [FAIL] Hardcoded path or cloud URI hit in: $f"
        hits=$((hits + 1))
    fi
    if grep -nE "$GENERIC_EMAIL_PATTERN" "$f"; then
        echo "  [FAIL] Email address hit in: $f"
        hits=$((hits + 1))
    fi
    if grep -nE "$GENERIC_IPV4_PATTERN" "$f"; then
        echo "  [FAIL] IPv4-like address hit in: $f"
        hits=$((hits + 1))
    fi
    if grep -nE "$GENERIC_TMP_PATTERN" "$f"; then
        echo "  [FAIL] Hardcoded temp path hit in: $f"
        hits=$((hits + 1))
    fi
    if [ -n "${EXTRA_DENY_REGEX:-}" ]; then
        if grep -niE "$EXTRA_DENY_REGEX" "$f"; then
            echo "  [FAIL] EXTRA_DENY_REGEX hit in: $f"
            hits=$((hits + 1))
        fi
    fi
done < <(find . -maxdepth 4 -type f \
    ! -path './.git' \
    ! -path './.git/*' \
    ! -name '*.mars' \
    ! -name '*.egd4' \
    ! -name '*.bin' \
    ! -name '*.o' \
    ! -name 'marsv4' \
    ! -name 'marsv4_cpu' \
    ! -name 'marsv4_metal' \
    ! -name 'marsv4_metal_src.inc' \
    ! -name '.DS_Store' \
    -print0)

echo "=== [2/4] Scanning binary weights (*.mars) and dataset headers (strings) ==="
BIN_PATTERN="${GENERIC_URI_PATTERN}|${GENERIC_EMAIL_PATTERN}"
if [ -n "${EXTRA_DENY_REGEX:-}" ]; then
    BIN_PATTERN="${BIN_PATTERN}|${EXTRA_DENY_REGEX}"
fi

for wf in weights/*.mars; do
    [ -e "$wf" ] || continue
    if strings -n 4 "$wf" | grep -niE "$BIN_PATTERN"; then
        echo "  [FAIL] Forbidden string in checkpoint: $wf"
        hits=$((hits + 1))
    fi
done

for df in data/*.egd4 data/*.bin; do
    [ -e "$df" ] || continue
    if { head -c 4096 "$df"; tail -c 4096 "$df"; } | strings -n 4 | grep -niE "$BIN_PATTERN"; then
        echo "  [FAIL] Forbidden string in dataset header/tail: $df"
        hits=$((hits + 1))
    fi
done

echo "=== [3/4] Checking for stray VCS metadata ==="
if [ -e .git ]; then
    echo "  [WARN] .git metadata present in tree (expected in a git checkout or worktree)"
fi

echo "=== [4/4] Verifying dataset SHA-256 manifest (relative paths) ==="
if [ -f data/SHA256SUMS.txt ]; then
    if grep -qE '^[^ ]+  /' data/SHA256SUMS.txt; then
        echo "  [FAIL] Absolute path in data/SHA256SUMS.txt"
        hits=$((hits + 1))
    fi
    (cd data && sha256sum -c SHA256SUMS.txt)
else
    echo "  [FAIL] Missing data/SHA256SUMS.txt"
    hits=$((hits + 1))
fi

if [ "$hits" -ne 0 ]; then
    echo "[CHECK-CLEAN FAIL] Found $hits violation(s)."
    exit 1
fi

echo "[CHECK-CLEAN PASS] 0 hygiene hits, 0 absolute paths/emails/URIs, SHA-256 verified."
