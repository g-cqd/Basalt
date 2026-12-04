// Everything the driver is told, and the usage text that documents it.
//
// Split from `BasaltRun.swift` so the file that *runs* a generation is only
// about running one. Nothing here is Basalt's API surface; it exists because a
// comparison against a process has to be driven as a process.
import Foundation

struct Arguments {
    var modelPath: String = ""
    var promptPath: String?
    var promptText: String?
    var tokens: Int = 64
    var contextLength: Int?
    var prefillChunk: Int?
    var jsonPath: String?
    var addBeginOfSequence: Bool?
    var ignoreEndOfSequence = false
    var measurePrefill = false
    var profileHost = 0
    var decodeBatch = 8
    var backends = "metal,reference"
    var aneHybrid = false
    var anePure = false
    var anePrefill = false
    var aneSplitShare: Double?
    var aneChunkWidth = 256
    var cacheBudgetBytes = 1 << 31
    var label = ""

    static func parse(_ argv: [String]) throws -> Arguments {
        var arguments = Arguments()
        var index = 0
        func value(_ flag: String) throws -> String {
            index += 1
            guard index < argv.count else { throw Failure("\(flag) needs a value") }
            return argv[index]
        }
        while index < argv.count {
            switch argv[index] {
                case "--model", "-m": arguments.modelPath = try value("--model")
                case "--prompt-file", "-f": arguments.promptPath = try value("--prompt-file")
                case "--prompt", "-p": arguments.promptText = try value("--prompt")
                case "--tokens", "-n": arguments.tokens = Int(try value("--tokens")) ?? 64
                case "--ctx", "-c": arguments.contextLength = Int(try value("--ctx"))
                case "--prefill-chunk": arguments.prefillChunk = Int(try value("--prefill-chunk"))
                case "--json": arguments.jsonPath = try value("--json")
                case "--bos": arguments.addBeginOfSequence = true
                case "--no-bos": arguments.addBeginOfSequence = false
                case "--ignore-eos": arguments.ignoreEndOfSequence = true
                case "--measure-prefill": arguments.measurePrefill = true
                case "--profile-host":
                    arguments.profileHost = Int(try value("--profile-host")) ?? 0
                case "--decode-batch":
                    arguments.decodeBatch = Int(try value("--decode-batch")) ?? 8
                case "--backends": arguments.backends = try value("--backends")
                case "--ane-hybrid": arguments.aneHybrid = true
                case "--ane": arguments.anePure = true
                case "--ane-prefill": arguments.anePrefill = true
                case "--ane-split": arguments.aneSplitShare = Double(try value("--ane-split")) ?? 0.625
                case "--ane-chunk": arguments.aneChunkWidth = max(8, Int(try value("--ane-chunk")) ?? 256)
                case "--cache-budget": arguments.cacheBudgetBytes = Int(try value("--cache-budget")) ?? (1 << 31)
                case "--label": arguments.label = try value("--label")
                case "--help", "-h": throw Failure(usage)
                default: throw Failure("unknown argument \(argv[index])\n\n\(usage)")
            }
            index += 1
        }
        guard !arguments.modelPath.isEmpty else { throw Failure("--model is required\n\n\(usage)") }
        guard arguments.promptPath != nil || arguments.promptText != nil else {
            throw Failure("--prompt-file or --prompt is required\n\n\(usage)")
        }
        return arguments
    }

    static let usage = """
        usage: basalt-run --model FILE.gguf (--prompt-file FILE | --prompt TEXT) [options]

          -n, --tokens N        tokens to generate (default 64)
          -c, --ctx N           KV cache capacity (default: prompt + tokens)
              --prefill-chunk N tokens per prefill forward pass (default: whole prompt,
                                which is what makes prefill one measurable phase)
              --measure-prefill time an isolated prefill on a fresh cache before generating
              --profile-host N  after generating, itemise a decode step's host time over N
                                further steps (needs N spare positions in the context)
              --decode-batch N  decode steps per submission (default 8; 1 is the
                                one-at-a-time path, unchanged)
              --bos/--no-bos    override the checkpoint's own BOS preference
              --ignore-eos      keep generating past a terminator, so the token count is fixed
              --backends LIST   comma-separated from metal,reference,sme,bnns,amx (default metal,reference)
              --ane-hybrid      Killer Combo: full fused ANE prefill -> compiled Metal decode
              --ane             Pure ANE end-to-end prefill & decode (0% GPU)
              --ane-prefill     per-layer ANE FFN prefill offload (auto-chunked at --ane-chunk)
              --ane-split F     Splash-style channel-split GPU+ANE FFN prefill (ane share 0.1..0.9)
              --ane-chunk N     fixed ANE prefill chunk width (default 256)
              --cache-budget N  KV cache byte ceiling (default 2 GiB)
              --json FILE       write the machine-readable record here
              --label TEXT      free-form tag copied into the record

        Sampling is greedy and cannot be changed. That is the point: greedy output is
        deterministic, so two engines can be checked for producing the same text before
        anyone compares how fast they produced it.
        """
}

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}
