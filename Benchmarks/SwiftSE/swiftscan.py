"""Finds Swift function declarations and their bodies in source text, without a Swift parser.

Enough of Swift's lexical grammar to match braces correctly: line and nested block comments, string literals with
interpolation (`\\( … )`, nesting), multi-line strings, raw strings (`#"…"#`, any number of `#`), and character-like
escapes. Everything else is code. A function is `func NAME` followed by a signature and a `{` at nesting depth equal to
the `func` keyword's, whose matching `}` closes the body; protocol requirements (no body) are skipped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Function:
    name: str
    #: Offsets into the source: the declaration (attributes and doc comment excluded) and the body's braces.
    decl_start: int
    body_open: int
    body_close: int
    #: Nesting depth of the declaration: 0 at file scope, 1 inside a type or extension, …
    depth: int

    def body(self, source: str) -> str:
        return source[self.body_open + 1:self.body_close]

    def signature(self, source: str) -> str:
        return source[self.decl_start:self.body_open].strip()

    def body_lines(self, source: str) -> int:
        return len([line for line in self.body(source).splitlines() if line.strip()])


def code_mask(source: str) -> list[bool]:
    """`True` for each character that is code: not inside a comment or a string literal's text (interpolations are
    code)."""
    mask = [True] * len(source)
    i, n = 0, len(source)
    # A stack of open contexts: ("string", hashes, multiline) or ("interp", paren_depth).
    stack: list[tuple] = []

    def in_string() -> bool:
        return bool(stack) and stack[-1][0] == "string"

    while i < n:
        c = source[i]
        if in_string():
            _, hashes, multiline = stack[-1]
            closer = ('"""' if multiline else '"') + "#" * hashes
            if source.startswith(closer, i):
                for k in range(i, i + len(closer)):
                    mask[k] = False
                i += len(closer)
                stack.pop()
                continue
            if c == "\\" and source.startswith("#" * hashes, i + 1):
                after = i + 1 + hashes
                if after < n and source[after] == "(":
                    for k in range(i, after + 1):
                        mask[k] = False
                    stack.append(("interp", 1))
                    i = after + 1
                    continue
                mask[i] = False
                if after < n:
                    mask[after] = False
                i = after + 1
                continue
            mask[i] = False
            i += 1
            continue
        # Code, possibly inside an interpolation.
        if source.startswith("//", i):
            end = source.find("\n", i)
            end = n if end == -1 else end
            for k in range(i, end):
                mask[k] = False
            i = end
            continue
        if source.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if source.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif source.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            for k in range(i, j):
                mask[k] = False
            i = j
            continue
        m = re.compile(r'(#*)("""|")').match(source, i)
        if m:
            hashes, quote = len(m.group(1)), m.group(2)
            for k in range(i, m.end()):
                mask[k] = False
            stack.append(("string", hashes, quote == '"""'))
            i = m.end()
            continue
        if stack and stack[-1][0] == "interp":
            if c == "(":
                stack[-1] = ("interp", stack[-1][1] + 1)
            elif c == ")":
                depth = stack[-1][1] - 1
                if depth == 0:
                    mask[i] = False
                    stack.pop()
                    i += 1
                    continue
                stack[-1] = ("interp", depth)
        i += 1
    return mask


_FUNC = re.compile(r"\bfunc\s+([A-Za-z_][A-Za-z0-9_]*|[^\s(<]+)")


def functions(source: str) -> list[Function]:
    """Every `func` with a body, in source order."""
    mask = code_mask(source)
    depth_at = [0] * (len(source) + 1)
    depth = 0
    for i, c in enumerate(source):
        depth_at[i] = depth
        if mask[i]:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
    depth_at[len(source)] = depth

    found = []
    for m in _FUNC.finditer(source):
        start = m.start()
        if not mask[start]:
            continue
        own = depth_at[start]
        # The body: the first `{` at the declaration's own depth after the parameter list closes. Generic constraints
        # and default arguments hold no braces at that depth; a closure default would, and is rare enough to skip.
        j, parens, body_open = m.end(), 0, None
        while j < len(source):
            c = source[j]
            if mask[j]:
                if c in "([":
                    parens += 1
                elif c in ")]":
                    parens -= 1
                elif c == "{" and parens == 0 and depth_at[j] == own:
                    body_open = j
                    break
                elif c == "}" and depth_at[j] <= own:
                    break  # left the enclosing scope: a requirement without a body
                elif c == "\n" and parens == 0 and _ends_requirement(source, j, mask):
                    break
            j += 1
        if body_open is None:
            continue
        k, level = body_open + 1, 1
        while k < len(source) and level:
            if mask[k]:
                if source[k] == "{":
                    level += 1
                elif source[k] == "}":
                    level -= 1
            k += 1
        if level == 0:
            found.append(Function(m.group(1), start, body_open, k - 1, own))
    return found


def _ends_requirement(source: str, newline: int, mask: list[bool]) -> bool:
    """Whether the next code line starts a new declaration, so the signature before it had no body."""
    rest = source[newline + 1:newline + 200]
    stripped = rest.lstrip()
    return bool(re.match(r"(@|func\b|var\b|let\b|init\b|subscript\b|static\b|public\b|private\b|internal\b|"
                         r"fileprivate\b|mutating\b|associatedtype\b|typealias\b|case\b|}|//|///)", stripped))


def replace_body(source: str, function: Function, body: str) -> str:
    """`source` with `function`'s body (between its braces) replaced."""
    return source[:function.body_open + 1] + body + source[function.body_close:]


def replace_declaration(source: str, function: Function, declaration: str) -> str:
    """`source` with `function`'s whole declaration (from `func` to its closing brace) replaced."""
    return source[:function.decl_start] + declaration + source[function.body_close + 1:]
