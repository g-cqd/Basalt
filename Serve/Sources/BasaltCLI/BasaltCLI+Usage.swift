import Foundation

extension BasaltCLI {
    static func printUsage() {
        writeStderr(
            """
            Basalt — Apple Silicon LLM CLI, OpenAI/Anthropic HTTP Server, MCP Server & FoundationModels Provider

            USAGE:
              basalt pull <hf-repo>[:file.gguf]                     Pull & cache a GGUF from Hugging Face Hub
              basalt --model <path.gguf> --prompt <text> [options]  Generate text (streams via FoundationModels)
              basalt --model <path.gguf> --embed <text>             Print L2-normalised dense embedding vector
              basalt --model <path.gguf> --info                     Print model metadata & active backends JSON
              basalt --model <path.gguf> --serve [options]          Start OpenAI + Anthropic HTTP/SSE & /mcp server
              basalt --model <path.gguf> --mcp                      Start stdio Model Context Protocol server

            OPTIONS:
              -m, --model <path>         Path to local GGUF or MLX checkpoint
                  --model-dir <dir>      Directory of models for multi-model LRU hot-swap serving
                  --max-models <int>     Max simultaneously loaded models in --model-dir (default: 2)
                  --ssd-cache <dir>      Cold-SSD KV + RHT-INT8 hybrid boundary prefix cache directory
                  --draft-model <path>   Optional smaller draft GGUF for cross-model speculative decoding
                  --dflash-model <path>  Optional DFlash 2 block-parallel speculative draft model
                  --dflash-ane           Offload DFlash 2 multi-tap feature fusion to Apple Neural Engine (INT8)
                  --mmproj <path.gguf>   Optional CLIP/SigLIP multimodal vision projector GGUF
                  --lora <path[:scale]>  GGUF LoRA adapter merged on load (repeatable; default scale 1.0)
                  --image <path|uri>     Attach an image to --prompt (repeatable, requires --mmproj)
                  --ane-hybrid           Killer Combo: Full fused ANE prefill -> Compiled Metal decode
                  --ane                  Pure ANE end-to-end prefill & decode (0% GPU usage)
                  --ane-prefill          Per-layer ANE FFN prefill offload (auto-chunked)
                  --ane-split <0.1..0.9> Splash-style channel-split GPU + ANE FFN prefill (e.g. 0.625)
                  --ane-chunk <int>      Fixed ANE prefill chunk width (default: 256)
                  --kv-cache <mode>      KV cache precision: f16 (default), f32, kivi4, kivi2, tq4, tq2
                  --ctx <int>            KV cache context capacity (default: 4096)
                  --slots <int>          LRU KV prefix-cache slot count (default: 4)
                  --fit                  Auto-size --ctx and --slots to fit safely in available RAM
              -n, --max-tokens <int>     Maximum generated tokens (default: 256; 8192 when thinking)
              -t, --temperature <float>  Sampling temperature (0 = greedy + lossless speculation;
                                         default 0, or 0.6 when thinking)
              --think / --no-think       Make a reasoning model think, or answer directly
              --thinking-budget <int>    Most reasoning tokens before the model must answer
              --hide-thinking            Print only the answer (reasoning goes to stderr otherwise)
              --mlock                    Lock the model's weights in memory so a busy machine cannot evict them
                                         between tokens (counts against vm.user_wire_limit)
                  --top-p <float>        Nucleus sampling threshold
                  --top-k <int>          Top-k sampling cutoff
                  --min-p <float>        Min-p sampling cutoff
                  --typical-p <float>    Locally typical sampling cutoff
                  --top-n-sigma <float>  Top-n-sigma logit cutoff
                  --presence-penalty <f> Additive presence penalty (default: 0.0)
                  --frequency-penalty <f> Frequency penalty per occurrence (default: 0.0)
                  --repeat-penalty <f>   Multiplicative repetition penalty (default: 1.0)
                  --dry-multiplier <f>   DRY anti-repetition multiplier (default: 0.0)
                  --dry-base <float>     DRY exponential base (default: 1.75)
                  --dry-allowed-length N DRY minimum matching span before penalty (default: 2)
                  --logprobs <0..20>     Print per-token log-probabilities + N top alternatives to stderr
                  --seed <uint64>        PRNG seed for reproducible sampling
                  --stop <string>        Stop sequence (may be specified multiple times)
                  --no-speculate         Disable speculative decoding
              -s, --system <text>        System prompt / instructions
                  --schema <file.json>   JSON Schema file for grammar-constrained generation (+ GaaD)
                  --regex <pattern>      Regex pattern for linear-time constrained generation
                  --grammar <file.gbnf>  GBNF recursive grammar file (root ::= ...)
                  --host <addr>          Server bind host (default: 127.0.0.1)
              -p, --port <uint16>        Server bind port (default: 8080)
                  --api-key <secret>     Require Bearer / x-api-key auth (or BASALT_API_KEY env var)
                  --cors-origin <origin> Allowlisted CORS origin (repeatable; default allows *)

            """)
    }
}
