#!/usr/bin/env bash
# Release-hygiene, relocatability, and integrity audit for Mars v4.
#
# Scans every non-VCS file in the working tree via full `strings -n 4` output
# for developer-specific absolute paths, email addresses, IPv4 literals, and
# cloud/HTTP(S) URIs. Verifies required SHA-256 manifests under data/ and
# weights/ with sha256sum or shasum and
# fails closed on a missing manifest, malformed manifest line, missing listed
# file, hash mismatch, or unlisted artifact.
#
# Usage: bash tools/check_clean_release.sh
# Optional: EXTRA_DENY_REGEX="..." adds an extra extended-regex check.
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SLASH='/'
PATH_PATTERN="${SLASH}home${SLASH}|${SLASH}Users${SLASH}|[Cc]:\\\\+Users\\\\+|[Cc]:${SLASH}Users${SLASH}|${SLASH}tmp${SLASH}|${SLASH}opt${SLASH}|${SLASH}usr${SLASH}local${SLASH}"
URI_PATTERN="gs:${SLASH}${SLASH}|s3:${SLASH}${SLASH}|az:${SLASH}${SLASH}|https?:${SLASH}${SLASH}"
EMAIL_PATTERN='[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
IPV4_PATTERN='(^|[^0-9.])([0-9]{1,3}\.){3}[0-9]{1,3}([^0-9.]|$)'
ALL_PATTERN="${PATH_PATTERN}|${URI_PATTERN}|${EMAIL_PATTERN}|${IPV4_PATTERN}"
if [ -n "${EXTRA_DENY_REGEX:-}" ]; then
    ALL_PATTERN="${ALL_PATTERN}|${EXTRA_DENY_REGEX}"
fi

# The standard SVG XML namespace is an identifier, not a fetchable URI.
# Strip only that exact attribute (fixed-string match, no regex escaping) before
# matching so real HTTP(S) links in SVG files are still reported.
SVG_NS="xmlns=\"http:${SLASH}${SLASH}www.w3.org${SLASH}2000${SLASH}svg\""

if ! command -v strings >/dev/null 2>&1; then
    printf '[CHECK-CLEAN FAIL] The strings utility is required for binary scanning.\n'
    exit 1
fi
if command -v sha256sum >/dev/null 2>&1; then
    SHA256_CMD=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
    SHA256_CMD=(shasum -a 256)
else
    printf '[CHECK-CLEAN FAIL] Neither sha256sum nor shasum is available.\n'
    exit 1
fi

hits=0
scanned=0
manifest_names=()

GIT_OK=0
if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    GIT_OK=1
fi

# Exact build artifacts that may be skipped only when git reports them as
# both untracked and ignored. Tracked files are always scanned.
EXCLUDABLE_ARTIFACTS="marsv4 marsv4_cpu marsv4_engine.o marsv4_train.o mac/marsv4_metal mac/marsv4_cpu mac/marsv4_metal_src.inc .DS_Store"

is_tracked() {
    git ls-files --error-unmatch -- "$1" >/dev/null 2>&1
}

is_ignored() {
    git check-ignore -q -- "$1" >/dev/null 2>&1
}

strip_svg_namespace() {
    awk -v lit="$SVG_NS" '{
        line = $0
        out = ""
        while ((i = index(line, lit)) > 0) {
            out = out substr(line, 1, i - 1)
            line = substr(line, i + length(lit))
        }
        print out line
    }'
}

report_match() {
    local f="$1" matches="$2"
    printf '  [FAIL] Forbidden path/email/IPv4/URI pattern in %s\n' "$f"
    printf '%s\n' "$matches" | head -n 5 | cut -c1-240 | sed 's/^/    /'
    hits=$((hits + 1))
}

scan_file() {
    local f="$1" out rc=0
    set +o pipefail
    out=$(strings -n 4 "$f" 2>/dev/null | strip_svg_namespace | grep -nEi -m 5 "$ALL_PATTERN") || rc=$?
    set -o pipefail
    if [ "$rc" -eq 0 ]; then
        report_match "$f" "$out"
    elif [ "$rc" -gt 1 ]; then
        printf '  [FAIL] Scan error in %s (grep exit %s)\n' "$f" "$rc"
        hits=$((hits + 1))
    fi
}

verify_manifest() {
    local dir="$1" manifest="$2"
    shift 2
    local manifest_path="$dir/$manifest"
    local before="$hits"
    local line path lineno=0 malformed=0 listed_count=0
    local -a listed_paths
    listed_paths=()

    printf '  Verifying %s\n' "$manifest_path"
    if [ ! -f "$manifest_path" ] || [ ! -r "$manifest_path" ]; then
        printf '  [FAIL] Missing required manifest: %s\n' "$manifest_path"
        hits=$((hits + 1))
        return
    fi

    while IFS= read -r line || [ -n "$line" ]; do
        lineno=$((lineno + 1))
        [ -z "$line" ] && continue
        if [[ ! "$line" =~ ^[0-9a-fA-F]{64}[[:space:]][[:blank:]*](.+)$ ]]; then
            printf '  [FAIL] Malformed manifest line %s:%d\n' "$manifest_path" "$lineno"
            hits=$((hits + 1))
            malformed=1
            continue
        fi
        path="${BASH_REMATCH[1]}"
        case "$path" in
            /*|..|../*|*/../*|*/..|*\\*|[A-Za-z]:*)
                printf '  [FAIL] Non-relative manifest path %s:%d: %s\n' "$manifest_path" "$lineno" "$path"
                hits=$((hits + 1))
                malformed=1
                continue
                ;;
        esac
        listed_paths[$listed_count]="$path"
        listed_count=$((listed_count + 1))
    done < "$manifest_path"

    if [ "$malformed" -eq 1 ] || [ "$listed_count" -eq 0 ]; then
        printf '  [FAIL] Manifest validation failed: %s\n' "$manifest_path"
        hits=$((hits + 1))
    fi

    if [ "$malformed" -eq 0 ] && [ "$listed_count" -gt 0 ]; then
        if ! ( cd "$dir" && "${SHA256_CMD[@]}" -c "$manifest" ); then
            printf '  [FAIL] SHA-256 verification failed for %s\n' "$manifest_path"
            hits=$((hits + 1))
        fi
    fi

    local f base p found is_artifact pat
    for f in "$dir"/*; do
        [ -f "$f" ] || continue
        base="${f##*/}"
        is_artifact=0
        for pat in "$@"; do
            case "$base" in
                $pat) is_artifact=1; break ;;
            esac
        done
        if [ "$is_artifact" -ne 1 ]; then
            continue
        fi
        found=0
        if [ "$listed_count" -gt 0 ]; then
            for p in "${listed_paths[@]}"; do
                p="${p#./}"
                if [ "$p" = "$base" ]; then
                    found=1
                    break
                fi
            done
        fi
        if [ "$found" -ne 1 ]; then
            printf '  [FAIL] Artifact not covered by %s: %s\n' "$manifest_path" "$f"
            hits=$((hits + 1))
        fi
    done

    if [ "$hits" -eq "$before" ]; then
        printf '  [OK] SHA-256 verified: %s\n' "$manifest_path"
        manifest_names+=("$manifest_path")
    fi
}

echo "=== [1/4] Detecting stray VCS metadata ==="
while IFS= read -r -d '' vcs; do
    rel="${vcs#./}"
    case "$rel" in
        .git)
            ;; # Top-level repository metadata is expected and skipped from scans.
        *)
            printf '  [FAIL] Stray VCS metadata: %s\n' "$rel"
            hits=$((hits + 1))
            ;;
    esac
done < <(find . \( -name '.git' -o -name '.hg' -o -name '.svn' -o -name '.bzr' \) -prune -print0)

echo "=== [2/4] Scanning files (full strings for text and binaries) ==="
while IFS= read -r -d '' f; do
    rel="${f#./}"
    skip=0
    for artifact in $EXCLUDABLE_ARTIFACTS; do
        if [ "$rel" = "$artifact" ]; then
            if [ "$GIT_OK" -eq 1 ] && ! is_tracked "$rel" && is_ignored "$rel"; then
                skip=1
            fi
            break
        fi
    done
    [ "$skip" -eq 1 ] && continue
    if [ ! -r "$f" ]; then
        printf '  [FAIL] Unreadable file: %s\n' "$rel"
        hits=$((hits + 1))
        continue
    fi
    scanned=$((scanned + 1))
    scan_file "$f"
done < <(find . \( -name '.git' -o -name '.hg' -o -name '.svn' -o -name '.bzr' \) -prune -o -type f -print0)
printf '  Scanned %d file(s).\n' "$scanned"

echo "=== [3/4] Verifying SHA-256 manifests ==="
verify_manifest "data" "SHA256SUMS.txt" "*.egd4" "*.bin"
verify_manifest "weights" "SHA256SUMS.txt" "*.mars"

echo "=== [4/4] Summary ==="
if [ "$hits" -ne 0 ]; then
    printf '[CHECK-CLEAN FAIL] Found %d violation(s) across %d scanned file(s).\n' "$hits" "$scanned"
    exit 1
fi
printf '[CHECK-CLEAN PASS] Scanned %d file(s) (full strings): no forbidden path/email/IPv4/URI patterns; SHA-256 manifests verified: %s.\n' "$scanned" "${manifest_names[*]}"
