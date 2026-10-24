# Basalt

A local inference engine for Apple silicon, in Swift.

Basalt loads transformer checkpoints from GGUF and MLX safetensors. Compiled Metal is the primary
inference acceleration path; BNNS provides a measured dense CPU alternative. MPS, MPSGraph, AMX and
ANE are separate optional providers, not interchangeable guarantees of model support or precision.
The dispatcher uses capabilities and supplied calibration estimates; it does not establish the fastest
backend for every model, shape or machine.

## Products

| Product | What it is | Reaches private API |
|---|---|---|
| `BasaltCore` | Protocols, the capability model, the dispatcher, the decode loop | No |
| `BasaltFormats` | GGUF and MLX loaders | No |
| `BasaltText` | Tokenizers and chat templates (Hugging Face swift-transformers, swift-jinja) | No |
| `BasaltStructured` | Constrained decoding to a JSON Schema, read and judged by AemiJSON | No |
| `BasaltBackends` | The reference backend every other one is judged against | No |
| `BasaltMetal` | Hand-written Metal kernels and compiled decode regions | No |
| `BasaltMPS` | `MPSMatrixMultiplication` | No |
| `BasaltMPSGraph` | MPSGraph, with optional device placement | One key |
| `BasaltAccelerate` | BNNS | No |
| `BasaltAMX` | The AMX coprocessor, M1 to M3 | Reserved instructions |
| `BasaltANE` | Compiled regions on the neural engine | AppleNeuralEngine |
| `CBasaltMeter` | Energy and DRAM counters, for measurement only | IOReport |

A client that must name no private API links the products marked "No".

## Requirements

macOS 27, Swift 6.4. Apple silicon.

## Development

See [AGENTS.md](AGENTS.md) for the commands and gates, and [docs/WHITE-PAPER.md](docs/WHITE-PAPER.md) for
the rules. `Scripts/quality.sh` is the single gate. Measurement tools live in `Benchmarks/`, a package of
their own. The [production release checklist](docs/roadmap/0026-production-release-readiness.md)
tracks remaining correctness, hardening, coverage and end-to-end performance work; ISA research is
not a release dependency.

The comparison driver can select CPU BNNS with `BasaltRun --backends bnns,reference`.
`bench.py compare-loaded --backends bnns,reference` applies that same selection to both release
executables; its default remains `metal,reference`.
The [component and reuse assessment](docs/diary/2026-10-24-07.md) states what to use, retain as an
optional provider, investigate once, or retire from active work. The older [API catalogue](docs/diary/2026-10-24-06.md)
is a record of possibilities, not an adoption queue. [Implementation follow-through](docs/diary/2026-10-24-08.md)
records the capability, precision and verification fixes. The [Qwen/Gemma architecture roadmap](docs/roadmap/0027-qwen-and-gemma-architecture-coverage.md)
tracks dense, efficient, unified and MoE decoder coverage separately from local memory fit and checkpoint acceptance.
