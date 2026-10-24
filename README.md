# Basalt

A local inference engine for Apple silicon, in Swift.

Basalt runs transformer checkpoints (GGUF and MLX safetensors) on whichever piece of the machine is
fastest for each operation: hand-written Metal kernels, Metal Performance Shaders, MPSGraph, the neural
engine, the AMX coprocessor, or BNNS. The core asks each backend what it can do and how fast it measured,
and picks per operation and per shape, because on one machine the spread across APIs for the same fp16
GEMM is twenty-fold.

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
A [ranked inference API inventory](docs/diary/2026-10-24-06.md) covers Metal 4, quantized MPS,
BNNS/Accelerate, Core ML and private routes, with measured results distinguished from candidates.
