#!/bin/sh
# Static analyzers for this package: deadwood (unused code), dolly (duplicated code) and arcleak (retain
# cycles and leaks), all from github.com/g-cqd, all syntax-level so they need no build.
#
#   Scripts/analyzers.sh            install the pinned releases if absent, then run all three
#   Scripts/analyzers.sh install    install only
#
# Each tool is pinned to a release and to the SHA-256 of its macOS arm64 archive, and the pin is checked
# before anything is executed. Baseline fingerprints move between versions, so an unpinned tool would make a
# gate go red for no change of ours. To upgrade: change VERSION and SHA together, run, and read the diff of
# findings before committing. The pins are the ones `ask` and AemiJSON use.
#
# dolly compares against .dolly-baseline.json: the duplication that predates the gate, mostly the request
# forwarding every backend repeats. Only a new clone fails; shrinking the baseline is roadmap work. deadwood
# and arcleak have no baseline. A finding is fixed, or accepted where it is with a reason
# (`// @dl:accept -- why`, `@dw:`, `@al:` on the line above the anchor).
#
# Exit: 0 clean, 1 a tool found something, 2 a tool could not be installed or run.
set -eu
cd "$(dirname "$0")/.."

VERSION_DEADWOOD=0.17.4
SHA_DEADWOOD=0cf5603d9b35e2c01e4b6c60ce44b910f5eece3f9eb4352349d24e1ff027eb3c
VERSION_DOLLY=0.15.4
SHA_DOLLY=7910fa2e3a4aced0c0200957117b03584eacd0f2d469d7ff4f35487f5007de76
VERSION_ARCLEAK=0.21.3
SHA_ARCLEAK=58ac90e204da8c2f0234fb6cd8c53a3d367d70a38a1fffec150641824506e51c

# Outside the repository, so a verification worktree reuses the download instead of repeating it.
CACHE="${BASALT_ANALYZERS_DIR:-$HOME/Library/Caches/basalt/analyzers}"

# Benchmarks/ is left out: the Benchmark plugin finds a global named `benchmarks` by name, which no
# syntax-level analyzer can see, so every benchmark looks like dead code. The corpus is otherwise the whole
# package: reachability and clone detection are whole-program, and a smaller corpus makes live code look dead.
CORPUS="Sources Tests"

fail() { printf '[FAIL] %s\n' "$1" >&2; exit "${2:-1}"; }

install_tool() {
    tool=$1 version=$2 sha=$3
    dir="$CACHE/$tool-$version"
    [ -x "$dir/$tool" ] && return 0
    [ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || fail "$tool: only macOS arm64 is pinned here" 2
    name="$tool-$version-macos-arm64"
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    printf '==> installing %s %s\n' "$tool" "$version"
    curl -fsSL --retry 3 -o "$scratch/$name.tar.gz" \
        "https://github.com/g-cqd/$tool/releases/download/v$version/$name.tar.gz" \
        || fail "$tool: download failed" 2
    actual=$(shasum -a 256 "$scratch/$name.tar.gz" | cut -d' ' -f1)
    [ "$actual" = "$sha" ] || fail "$tool: archive hash $actual is not the pinned $sha" 2
    tar -xzf "$scratch/$name.tar.gz" -C "$scratch"
    mkdir -p "$dir"
    cp "$scratch/$name/$tool" "$dir/$tool"
    reported=$("$dir/$tool" --version 2>/dev/null || true)
    [ "$reported" = "$version" ] || { rm -rf "$dir"; fail "$tool reports '$reported', not $version" 2; }
}

install_tool deadwood "$VERSION_DEADWOOD" "$SHA_DEADWOOD"
install_tool dolly "$VERSION_DOLLY" "$SHA_DOLLY"
install_tool arcleak "$VERSION_ARCLEAK" "$SHA_ARCLEAK"
[ "${1:-}" = "install" ] && exit 0

run() {
    tool=$1 version=$2
    shift 2
    printf '==> %s %s\n' "$tool" "$version"
    # --strict: a warning fails, a note never does. Each tool reads its own .<tool>.json.
    # shellcheck disable=SC2086
    "$CACHE/$tool-$version/$tool" analyze --strict --no-cache --relative-to . "$@" $CORPUS \
        || failed=1
}

failed=0
run deadwood "$VERSION_DEADWOOD"
run dolly "$VERSION_DOLLY" --baseline .dolly-baseline.json
run arcleak "$VERSION_ARCLEAK"
[ "$failed" -eq 0 ] || fail "a static analyzer reported findings (accept one with a directive and a reason, never silently)"
printf '[OK] analyzers clean\n'
