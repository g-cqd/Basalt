#!/bin/sh
# The quality gate for this package. One entry point, so a check cannot be forgotten because
# someone remembered a different command.
#
#   Scripts/quality.sh            format, lint, analyze, then build and test
#   Scripts/quality.sh --check    verify only: fails if the tree is not already canonical
#
# The rules are NOT this script's opinion. `.swift-format` and `.swiftlint.yml` are aemi's canonical
# configuration, copied by `aemi/scripts/sync-config.sh`, and the reusable swift-quality workflow fails
# on any drift from them. swift-format owns style; SwiftLint is configured with `only_rules`, so it
# contributes the size and complexity metrics formatting cannot express and never fights the formatter.
#
# Exit codes: 0 clean, 1 drift or a violation, 2 a tool is missing.
set -eu
cd "$(dirname "$0")/.."

check_only=0
[ "${1:-}" = "--check" ] && check_only=1

fail() { printf '\n[FAIL] %s\n' "$1" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || { printf '[FAIL] %s not found. %s\n' "$1" "$2" >&2; exit 2; }; }

SF=$(command -v swift-format || xcrun -f swift-format 2>/dev/null || true)
[ -n "$SF" ] || { printf '[FAIL] swift-format not found. Install a Swift 6.4 toolchain.\n' >&2; exit 2; }
need swiftlint "Install with: brew install swiftlint"

[ -f .swift-format ] || fail ".swift-format missing — sync it with aemi/scripts/sync-config.sh"
[ -f .swiftlint.yml ] || fail ".swiftlint.yml missing — sync it with aemi/scripts/sync-config.sh"

# Named rather than `Benchmarks`/`Serve`, which would descend into `.build` checkouts.
SWIFT_PATHS="Sources Tests Package.swift Benchmarks/Package.swift Benchmarks/BasaltBenchmarks \
Benchmarks/Comparison/BasaltRun Benchmarks/GPURoof Serve/Package.swift Serve/Sources Serve/Tests"

if [ "$check_only" -eq 1 ]; then
    printf '==> swift-format (check)\n'
    # shellcheck disable=SC2086
    "$SF" lint --strict --recursive --configuration .swift-format $SWIFT_PATHS \
        || fail "formatting drift — run Scripts/quality.sh to fix"
else
    printf '==> swift-format (format)\n'
    # shellcheck disable=SC2086
    "$SF" format --in-place --recursive --configuration .swift-format $SWIFT_PATHS
fi

printf '==> swiftlint (metrics, --strict)\n'
swiftlint lint --strict --quiet --config .swiftlint.yml Sources Serve/Sources || fail "SwiftLint metric violations"

printf '==> no TODO or FIXME in Swift sources\n'
# Work is tracked in docs/roadmap, not in shipped comments.
if git ls-files -- '*.swift' | xargs grep -nE '(TODO|FIXME)'; then
    fail "TODO/FIXME markers are not allowed; add a roadmap entry instead"
fi

printf '==> static analyzers (deadwood, dolly, arcleak)\n'
Scripts/analyzers.sh || fail "static analyzer findings"

printf '==> coverage report regression\n'
need python3 "Install Python 3 to report test coverage exclusions."
python3 Scripts/test_test_report.py || fail "coverage report regression"
python3 Scripts/test_run_tests.py || fail "test launcher regression"
python3 -m unittest discover -s Benchmarks/Comparison -p 'test_*.py' || fail "comparison protocol regression"

printf '==> native workspace (rustfmt, clippy, tests)\n'
# Native/ is Rust: machine-code readers for the GPU and the neural engine. Its lints live in Native/Cargo.toml
# (pedantic, no unsafe, no unchecked arithmetic or indexing outside tests) and are errors here.
need cargo "Install Rust with rustup (https://rustup.rs)."
if [ "$check_only" -eq 1 ]; then
    cargo fmt --manifest-path Native/Cargo.toml --all --check || fail "Rust formatting drift — run Scripts/quality.sh to fix"
else
    cargo fmt --manifest-path Native/Cargo.toml --all
fi
cargo clippy --manifest-path Native/Cargo.toml --release --all-targets -- -D warnings || fail "clippy findings in Native/"
cargo test --manifest-path Native/Cargo.toml --release --quiet || fail "Native/ tests fail"

printf '==> benchmarks package builds\n'
swift build --package-path Benchmarks -c release || fail "the benchmarks package does not build"

printf '==> serve package builds and tests (release)\n'
swift test --package-path Serve -c release || fail "the serve package tests failed"

printf '==> build and test (release)\n'
# Optimized tests with testability explicitly enabled: a debug build measures a program nobody ships.
# A test whose checkpoint is absent is cancelled with its path, not failed, so this is green on a
# machine that has not downloaded the fixtures and complete on one that has (Scripts/fixtures.sh).
# Retain console/events/status on every outcome, and report exclusions even after a test failure.
# Missing completion records are not a green run. The launcher prints its artifact directory.
python3 Scripts/run-tests.py

printf '\n[OK] clean\n'
