---
status: pending
blocked-by: 
date: 2026-10-22
---

# 0003 — Read model JSON through the tape parser

`BasaltFormats` decodes `config.json`, `tokenizer_config.json` and the safetensors header through
`JSONDecoder` into its own `JSONValue`. `BasaltText` already replaced that for `tokenizer.json`, for
two measured reasons recorded in the manifest: Swift string keys merge canonically equivalent entries,
and the `try?` cascade made a 17 MB file cost 6.87 s against 0.32 s through ADJSON's tape.

## What lands

The same ADJSONCore path in `BasaltFormats`, characterisation tests that pin today's decoded values
first, and the load time before and after on a real checkpoint.
