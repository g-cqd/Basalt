"""The declarations a task's file uses from the rest of its module, bodies left out: what a developer would see by jumping
to a definition. Without them a model guesses the API of `DiffLimits` or `Arena` from a name, and a third of the
no-thinking compile errors on aemi were exactly those guesses.

A type's outline is its declaration and every extension of it in the module, with function bodies elided and comments
dropped. The types included are those named in the task's file (outside comments and strings) and declared in another
file of the module, most-mentioned first, until a character budget is spent.
"""
from __future__ import annotations

import re
from pathlib import Path

from swiftscan import code_mask, functions

DECLARATION = re.compile(r"\b(struct|enum|class|actor|protocol|extension)\s+([A-Z][A-Za-z0-9_]*)")
IDENTIFIER = re.compile(r"\b[A-Z][A-Za-z0-9_]*\b")


def outline(text: str) -> str:
    """`text` with function bodies elided (outermost only) and comments removed; blank lines dropped."""
    pieces, cursor, inside_until = [], 0, -1
    for function in sorted(functions(text), key=lambda f: f.body_open):
        if function.body_open < inside_until:
            continue
        pieces += [text[cursor:function.body_open + 1], " … }"]
        cursor = inside_until = function.body_close + 1
    pieces.append(text[cursor:])
    joined = "".join(pieces)
    mask = code_mask(joined)
    # Keep string literals (they can be defaults worth seeing); drop comments only.
    kept = []
    i = 0
    while i < len(joined):
        if not mask[i] and joined.startswith(("//", "/*"), i):
            end = joined.find("\n", i) if joined.startswith("//", i) else joined.find("*/", i) + 2
            end = len(joined) if end <= 0 else end
            i = end
            continue
        kept.append(joined[i])
        i += 1
    return "\n".join(line.rstrip() for line in "".join(kept).splitlines() if line.strip())


def declarations(source: str) -> list[tuple[str, str]]:
    """(type name, outline) for every top-level type declaration or extension in `source`."""
    mask = code_mask(source)
    depth, depth_at = 0, []
    for i, character in enumerate(source):
        depth_at.append(depth)
        if mask[i]:
            depth += character == "{"
            depth -= character == "}"
    found = []
    for match in DECLARATION.finditer(source):
        if not mask[match.start()] or depth_at[match.start()] != 0:
            continue
        brace = source.find("{", match.end())
        while brace != -1 and not mask[brace]:
            brace = source.find("{", brace + 1)
        if brace == -1:
            continue
        level, k = 1, brace + 1
        while k < len(source) and level:
            if mask[k]:
                level += source[k] == "{"
                level -= source[k] == "}"
            k += 1
        line_start = source.rfind("\n", 0, match.start()) + 1
        found.append((match.group(2), outline(source[line_start:k])))
    return found


class ModuleIndex:
    """Outlines of every type declared in a module's sources, by name."""

    def __init__(self, module_root: Path, skip_lines: int = 900):
        self.files: dict[str, list[tuple[str, str]]] = {}
        for path in sorted(module_root.rglob("*.swift")):
            text = path.read_text()
            if len(text.splitlines()) <= skip_lines:  # generated tables are data, not API
                self.files[str(path)] = declarations(text)

    def context(self, file: Path, source: str, budget: int = 12000) -> str:
        """Outlines of the types `source` names that other files declare, most-mentioned first, within `budget`
        characters."""
        mask = code_mask(source)
        code = "".join(c if m else " " for c, m in zip(source, mask))
        own = {name for name, _ in declarations(source)}
        counts: dict[str, int] = {}
        for name in IDENTIFIER.findall(code):
            counts[name] = counts.get(name, 0) + 1
        by_name: dict[str, list[str]] = {}
        for path, entries in self.files.items():
            if Path(path).resolve() == file.resolve():
                continue
            for name, text in entries:
                by_name.setdefault(name, []).append(text)
        parts, used = [], 0
        for name in sorted((n for n in counts if n in by_name and n not in own), key=lambda n: (-counts[n], n)):
            text = "\n".join(by_name[name])
            if used + len(text) > budget:
                continue
            parts.append(text)
            used += len(text)
        return "\n\n".join(parts)
