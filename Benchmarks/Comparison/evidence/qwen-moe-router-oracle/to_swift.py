#!/usr/bin/env python3
"""Wraps rows.txt (from generate.py) as the Swift fixture the tests replay.

    to_swift.py rows.txt > Tests/BasaltCoreTests/QwenMoERoutingOracleFixture.swift
"""
import sys

rows = [line.rstrip("\n") for line in open(sys.argv[1]) if line.strip()]
print("// Rows of the Qwen3.5 MoE router oracle: see QwenMoERoutingOracleTests for the format and how they were produced.")
print("extension QwenMoERoutingOracleTests {")
# swift-format indents a multi-line string literal's lines to its closing delimiter, so emit that shape.
print('    static let rows = """')
for row in rows:
    print("        " + row)
print('        """')
print("}")
