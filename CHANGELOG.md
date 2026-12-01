# Changelog

All notable changes to `Basalt` are documented here.

## Unreleased

- Extracted `Basalt` into its standalone public repository `g-cqd/Basalt` (preserving 336 commits of history from `RP/basalt`), including the zero-dependency Rust `Native/` workspace (`agx`, `ane`, `binary`) and 23 AGX/ANE domain specifications.
- Migrated dependencies to canonical `g-cqd/Aemi` and `g-cqd/AemiJSON`, replacing all remaining Foundation `JSONDecoder`/`JSONEncoder` calls in `BasaltCore`, `BasaltFormats`, and `BasaltText` with `AemiJSON`.
- Added Apple9+ (M3 / `applegpu_g15g`) GEMV full-occupancy pinning in `MetalKernelOccupancyTests` alongside Apple7–8 (M1/M2) pins, and recorded the M3 `h15g` ANE `sin(x=)`/`cos(x=)` MIL compiler expansion in `ANEGraphConstraints`.
- Added `LICENSE`, `SECURITY.md`, `PRIVACY.md`, `CONTRIBUTING.md`, `.gitignore`, and registered `g-cqd/Basalt` in `g-cqd/AemiFamily`.
