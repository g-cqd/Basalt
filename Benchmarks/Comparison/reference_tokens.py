#!/usr/bin/env python3
"""Derive llama.cpp's greedy token identifiers for a prompt, for pinning in tests.

`bench.py verify` compares the two engines as *text*, which is the strongest
check that needs no patching of either engine and is also the check that folds
tokenisation into the answer. On a model whose tokeniser Basalt spells
differently — TinyLlama's SentencePiece, for one — a text comparison reports a
divergence that is entirely about the prompt and says nothing about the
arithmetic. And on a model Basalt's *tokeniser* refuses outright, such as an
OLMo-2 whose header names a pre-tokeniser this package does not implement, a
text comparison cannot run at all even though every block in the file is one
this runtime computes correctly.

So this produces the other artefact: the prompt as identifiers, and the greedy
continuation as identifiers, both from llama.cpp. A Swift test feeds the first
straight into `LanguageModel` and compares what comes back against the second,
with no tokeniser of Basalt's anywhere in the loop.

**What is exact here and what is inferred.** The prompt identifiers are exact —
`llama-tokenize --ids` prints llama.cpp's own segmentation. The continuation
identifiers are a re-tokenisation of llama.cpp's output text, because its CLI
emits text and not identifiers, and re-tokenising is not guaranteed to reproduce
a generation's identifier sequence. Two checks are applied and recorded rather
than assumed: the re-tokenisation must produce exactly as many identifiers as
llama.cpp reports decode steps, and it must begin where the prompt ends. A
record where either fails is written with `exact: false` and should not be
pinned.

Usage:
    ./reference_tokens.py MODEL.gguf --prompt-file P.txt --tokens 24
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLAMA_BIN = Path("/tmp/llamacpp/build/bin")
MODELS = Path("/tmp/basalt-models")


def tokenize(model: Path, text: str, add_bos: bool) -> list[int]:
    scratch = Path("/tmp/reference-tokens-input.txt")
    scratch.write_text(text)
    argv = [
        str(LLAMA_BIN / "llama-tokenize"), "-m", str(model), "-f", str(scratch), "--ids"
    ]
    if not add_bos:
        argv.append("--no-bos")
    out = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    match = re.search(r"\[[\d,\s]*\]", out)
    if not match:
        raise SystemExit(f"llama-tokenize produced no id list:\n{out}")
    return json.loads(match.group(0))


def complete(model: Path, prompt_file: Path, tokens: int, context: int) -> tuple[str, int]:
    """llama.cpp's greedy continuation, and the number of decode steps it took.

    `--ignore-eos` is passed for the same reason `bench.py` passes it: both
    engines must do the same fixed amount of work. On llama.cpp it biases the
    end-of-sequence logit to -inf, so the token is never chosen -- which is a
    stronger statement than "do not stop here", and the two are only the same on
    a prompt whose greedy continuation never reaches the end of sequence.
    """
    argv = [
        str(LLAMA_BIN / "llama-completion"),
        "-m", str(model), "-f", str(prompt_file),
        "-no-cnv", "--no-escape", "--no-display-prompt",
        "-n", str(tokens), "--temp", "0", "--top-k", "1", "-s", "0",
        "--ignore-eos", "-c", str(context), "-ngl", "99", "--no-warmup",
    ]
    result = subprocess.run(argv, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"llama.cpp failed:\n{result.stderr[-2000:]}")
    steps = re.search(r"eval time\s*=\s*[\d.]+ ms /\s*(\d+) runs", result.stderr)
    text = result.stdout
    # The CLI's fixed epilogue, verified in bench.py by generating several
    # lengths from one prompt and differencing them.
    if text.endswith("\n\n"):
        text = text[:-2]
    return text, int(steps.group(1)) if steps else -1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--context", type=int, default=1024)
    args = parser.parse_args()

    model = Path(args.model)
    if not model.is_absolute():
        model = MODELS / model
    prompt_file = Path(args.prompt_file)
    prompt_text = prompt_file.read_text()

    with_bos = tokenize(model, prompt_text, add_bos=True)
    without_bos = tokenize(model, prompt_text, add_bos=False)
    completion, steps = complete(model, prompt_file, args.tokens, args.context)

    # Tokenised across the join rather than on the completion alone. A
    # SentencePiece vocabulary treats the start of a string as a word boundary
    # and prefixes it, so tokenising a completion that begins with a space
    # produces a leading identifier the generation never emitted -- measured
    # here as 26 identifiers for 24 generated tokens on TinyLlama, and 25 for 24
    # on Gemma. Tokenising `prompt + completion` puts that boundary where it
    # really was, and gives a check worth having: the result must *begin* with
    # the prompt's own identifiers, so a segmentation that shifted anywhere is
    # visible rather than assumed away.
    whole = tokenize(model, prompt_text + completion, add_bos=True)
    prefix_intact = whole[: len(with_bos)] == with_bos
    continuation = whole[len(with_bos):] if prefix_intact else []

    # `steps + 1`, not `steps`. llama.cpp counts the prompt's own forward pass
    # under "prompt eval time" and the token sampled from it is not a decode
    # run, so a generation of N tokens reports N-1 runs. Getting this wrong
    # would make every record fail its own check and the check would be dropped.
    exact = prefix_intact and len(continuation) == steps + 1
    record = {
        "model": model.name,
        "prompt_text": prompt_text,
        "prompt_ids_with_bos": with_bos,
        "prompt_ids_without_bos": without_bos,
        "completion_text": completion,
        "completion_ids": continuation,
        "llamacpp_decode_steps": steps,
        "prompt_prefix_intact": prefix_intact,
        "exact": exact,
        "note": (
            "completion_ids is a re-tokenisation of completion_text. It has as "
            "many identifiers as llama.cpp generated tokens (one prompt-eval "
            "token plus llamacpp_decode_steps decode runs), which is the "
            "available check that the segmentation is the generation's own."
            if exact
            else "REJECTED: the re-tokenisation has a different length from "
            "llama.cpp's own token count, so it is not the generation's "
            "segmentation and must not be pinned."
        ),
    }
    print(json.dumps(record, indent=2))
    return 0 if exact else 1


if __name__ == "__main__":
    sys.exit(main())
