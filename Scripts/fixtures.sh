#!/bin/sh
# Downloads the model checkpoints the tests and the comparison read, and verifies each against the size and
# SHA-256 in Scripts/fixtures.manifest.
#
#   Scripts/fixtures.sh            the `core` tier
#   Scripts/fixtures.sh extra      core plus the `extra` tier
#   Scripts/fixtures.sh --list     what is present and what is missing, without downloading
#
# Destination: ${BASALT_MODELS:-/tmp/basalt-models}, which is where the tests look. /tmp is cleared on
# reboot, so run this again after one. A file that is present and verifies is left alone; one that fails
# verification is removed and fetched again once, then reported.
#
# The URL names `main` of the repository, which can move, so the hash is the contract: a changed upstream file
# fails here by name instead of making a test disagree with llama.cpp for a reason that is not the engine.
#
# Exit: 0 every wanted file present and verified, 1 a file failed, 2 a tool is missing.
set -eu
cd "$(dirname "$0")/.."

DEST="${BASALT_MODELS:-/tmp/basalt-models}"
MANIFEST=Scripts/fixtures.manifest
tier=core
list=0
case "${1:-}" in
    --list) list=1 ;;
    extra) tier=extra ;;
    core|"") ;;
    *) printf 'usage: fixtures.sh [core|extra|--list]\n' >&2; exit 2 ;;
esac
for tool in curl shasum awk; do
    command -v "$tool" >/dev/null 2>&1 || { printf '[FAIL] %s not found\n' "$tool" >&2; exit 2; }
done

wanted() {
    # core always; extra only when asked.
    awk -F'\t' -v tier="$tier" '/^#/ || NF < 5 { next } $1 == "core" || tier == "extra" { print }' "$MANIFEST"
}

verify() {
    file=$1 bytes=$2 sha=$3
    [ -f "$file" ] || return 1
    [ "$(wc -c < "$file" | tr -d ' ')" = "$bytes" ] || return 1
    [ "$(shasum -a 256 "$file" | cut -d' ' -f1)" = "$sha" ]
}

mkdir -p "$DEST"
plan=$(mktemp)
trap 'rm -f "$plan"' EXIT
wanted > "$plan"
# Read from a file, not a pipe: an `exit` inside a piped loop would end only its subshell.
while IFS="$(printf '\t')" read -r _ name repo bytes sha remote; do
    remote="${remote:-$name}"
    file="$DEST/$name"
    if verify "$file" "$bytes" "$sha"; then
        printf 'ok       %s\n' "$name"
        continue
    fi
    if [ "$list" -eq 1 ]; then
        printf 'MISSING  %s (%s bytes)\n' "$name" "$bytes"
        continue
    fi
    for attempt in 1 2; do
        printf 'fetching %s (%s MB)\n' "$name" "$((bytes / 1000000))"
        # -C - resumes a partial file; -f turns an HTTP error into a failure instead of saving its body.
        curl -fsSL --retry 3 -C - -o "$file" "https://huggingface.co/$repo/resolve/main/$remote" || true
        verify "$file" "$bytes" "$sha" && break
        rm -f "$file"
        [ "$attempt" -eq 2 ] && { printf 'FAILED   %s does not match its pinned size and SHA-256\n' "$name" >&2; exit 1; }
    done
    printf 'ok       %s\n' "$name"
done < "$plan"
