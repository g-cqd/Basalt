# DRY against llama.cpp's own code

`harness.cpp` compiles `llama_sampler_dry_apply` from ggml-org/llama.cpp at the pinned commit (`c060ca974c773c7c3d17fd1b66dc9d312bc292c0`)
with its ring buffer and context struct, extracted unedited by `extract.py`, behind four type shims. `generate.py` writes 600 seeded
cases. The driver runs each through llama.cpp's code and prints the resulting logits; those rows are the expected values in
`DRYLlamaOracleTests`.

Facts about the pinned source that decide what "equal to llama.cpp" means here:
- `llama_sampler_init_dry` clamps a negative window to 0, which disables the sampler (the "whole context" spelling is converted by the
  caller). Here `window == nil` is the whole history and zero or less is off.
- `dry_allowed_length` is passed through an `int` unchecked. Here a negative value is read as zero.
- At an allowed length of zero, a token that follows another in the history is recorded with a repeat of zero and penalised by
  `multiplier * base^0`: `if (repeat_len >= allowed_length)` admits zero, and the max-tracking map treats "absent" and "zero" as different.
- A NaN multiplier is "enabled" there (`multiplier != 0`); here a multiplier or base that is not finite is inactive.
