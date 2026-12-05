# Security Policy

## Scope

`Basalt` is a local Apple Silicon inference engine, HTTP/MCP server (`Serve/`), and GPU/ANE compiler research workspace (`Native/`):

- **Untrusted local inputs:** Model loaders (`BasaltFormats`), tokenizers (`BasaltText`, `BasaltCore.GGUFTokenizer`), constrained decoding (`BasaltStructured`), cold-SSD cache snapshots (`SSDPrefixCacheStore`), image decoding (`ImageLoader` via Apple `ImageIO`/`CoreGraphics`), and compute backends parse untrusted checkpoints (GGUF, Safetensors, MLX, tokenizer JSON, images) locally and are designed to fail closed before allocating unbounded memory.
- **Private API isolation:** Private framework and hardware-opcode access is strictly isolated to optional targets (`BasaltANE`, `BasaltAMX`, `BasaltMPSGraph`, `CBasaltMeter`). `BasaltCore`, `BasaltFormats`, `BasaltText`, `BasaltStructured`, `BasaltBackends`, `BasaltMetal`, `BasaltAccelerate`, `BasaltMPS`, and `BasaltFoundationModels` link only public Apple SDK frameworks.
- **HTTP/MCP server (`Serve/`):** `BasaltHTTPRouter` binds to `127.0.0.1` by default, enforces a 4 MiB request-body cap via `BodyLimitMiddleware`, adds standard `SecurityHeadersMiddleware`, and validates MCP Origin headers via `AemiMCPHTTP`. It includes **no built-in authentication** — keep it on loopback or place it behind an authenticating reverse proxy.
- **Rust research workspace (`Native/`):** `agx`, `ane`, and `binary` are offline, bounds-checked readers and bounded assemblers with zero third-party dependencies and zero `unsafe` Rust; they never execute their input.

## Supported Versions

Security fixes land on `main` and the latest tagged release (when releases are published). Pin a specific tag or commit revision for reproducible builds.

## Reporting a Vulnerability

Report security issues privately via
[GitHub Security Advisories](https://github.com/g-cqd/Basalt/security/advisories/new). Do not open public
issues with exploit details or malformed-checkpoint PoCs before triage. Include the commit or version,
macOS/hardware generation, and a minimal reproduction.

## Response Targets (Best-Effort, Solo Maintainer)

This project is maintained by a single developer on a best-effort basis; the targets below are realistic
guidelines rather than contractual SLAs:

| Milestone | Best-effort target |
| --- | --- |
| Private acknowledgement | Within **7–14 days** |
| Initial triage & severity confirmation | Within **30 days** |
| Fix & advisory — **Critical** | Within **30 days** (sooner when actively exploited) |
| Fix & advisory — **High** | Within **60–90 days** |
| Fix — **Medium / Low** | Next scheduled release, as time permits |

Security fixes in released versions are published with a GitHub Security Advisory (and CVE identifier where
applicable) and named in the release notes.

## Release Verification & Supply-Chain Integrity

All commits on `main` and release tags are signed with GPG key `9FE7C7E8522EE497` (fingerprint:
`1BF1 901A 8C67 2E9B C12E 1B31 9FE7 C7E8 522E E497`).

Verify a tag before use:

```sh
git tag -v <tag>
```
