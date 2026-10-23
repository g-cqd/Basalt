# ANE static-analysis evidence

Complete REA CLI Evidence records, not snapshots of runtime execution or original source code:

- `jit-load-26B5112a.json`: `ev_32ded920f8a6a9008e63f2f1b8e1c447098c1b41fb447fb5e786b5d65041950f`.
  Extracted AppleNeuralEngine image SHA-256 `bc9cccb3dcad97483fd1d8da86fb64293a857cddff39bea83161e20745dbfc13`.
  External shared-cache selector stubs remain unresolved in its pseudocode.
- `debug-options-26B5112a.json`: `ev_4d16b638e8766ded1f7d3ad9b5c895d19aad327f2348d459e69ceec762672522`.
  Shipped ANECompilerService universal image SHA-256
  `7a0d23b79015d00fb21d4b0cb96cc06cfd664408ec5ee7b1d584e5b8ad77d416`.

REA 6.5.0, Hopper, macOS 27.2 build 26B5112a, captured 2026-10-23. The records preserve provider/profile
identity and limitations. No Apple framework image is redistributed here.

The MCP Hopper lifecycle was stuck on cleanup from an earlier cancelled analysis. Fresh public CLI
`rea decompile PATH --procedure=SELECTOR --provider hopper --format json` sessions succeeded and closed
their owned documents. No server configuration or another process was changed.
