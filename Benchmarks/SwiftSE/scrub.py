"""Strips identifying data from text mined out of ask sessions before it goes into a benchmark.

Removed: the machine's user name and home paths, names and email addresses of both development identities, the terms
the personal side forbids (company and product names), host names, email addresses, IP addresses, UUIDs, and anything
shaped like a credential. The terms are read at run time from the `dev-identity` configuration, so this file names
none of them. What a benchmark statement needs — code identifiers, package names, the request itself — is kept.
"""
from __future__ import annotations

import getpass
import json
import os
import re
from pathlib import Path

CONFIG = Path("~/.config/dev-identity/sides.json").expanduser()

# Credential shapes first, so a token is never half-replaced by a later, broader pattern.
SECRETS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[abpors]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),  # JWT
    re.compile(r"(?i)\b(?:api[_-]?key|token|secret|password|passwd)\s*[:=]\s*\S+"),
]
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
LOCAL_HOST = re.compile(r"\b[A-Za-z0-9-]+\.local\b")
LONG_TOKEN = re.compile(r"\b(?=[A-Za-z0-9+/_-]*\d)(?=[A-Za-z0-9+/_-]*[A-Za-z])[A-Za-z0-9+/_-]{40,}={0,2}")


def identity_terms(config: Path = CONFIG) -> list[str]:
    """Names, accounts, emails and forbidden terms of both identities, longest first."""
    terms: set[str] = {getpass.getuser()}
    if config.is_file():
        sides = json.loads(config.read_text()).get("sides", {})
        for side in sides.values():
            for key in ("name", "email", "gh_account"):
                value = side.get(key)
                if isinstance(value, str) and value:
                    terms.add(value)
                    if key == "email":
                        terms.add(value.split("@")[0])
                    if key == "name":
                        terms.update(part for part in value.split() if len(part) >= 4)
            terms.update(term for term in side.get("forbidden", []) if isinstance(term, str) and term)
    # The public handle the repositories live under is kept: the benchmark ships in one of them.
    terms.discard("g-cqd")
    return sorted((term for term in terms if len(term) >= 3), key=len, reverse=True)


def work_session_prefixes(config: Path = CONFIG) -> list[str]:
    """Session directory names (ask stores sessions by working directory, `/` as `-`) under the work identity's
    folders: sessions that are never read."""
    if not config.is_file():
        return []
    sides = json.loads(config.read_text()).get("sides", {})
    prefixes = []
    for side, values in sides.items():
        if side == "personal":
            continue
        for folder in values.get("folders", []):
            path = os.path.expanduser(folder).rstrip("/")
            prefixes.append(path.replace("/", "-").lstrip("-"))
    return prefixes


def is_work_session(directory: str, config: Path = CONFIG) -> bool:
    """Whether a session directory belongs to work: under a work folder, or named after a forbidden term (a work
    checkout copied somewhere else, such as Downloads)."""
    if any(directory.startswith(prefix) for prefix in work_session_prefixes(config)):
        return True
    if not config.is_file():
        return False
    personal = json.loads(config.read_text()).get("sides", {}).get("personal", {})
    # Past the home directory, which every name starts with and which spells the user's own name.
    home = os.path.expanduser("~").replace("/", "-").lstrip("-")
    rest = directory[len(home):] if directory.startswith(home) else directory
    return any(term.lower() in rest.lower() for term in personal.get("forbidden", []) if len(term) >= 3)


def scrub(text: str, terms: list[str] | None = None) -> str:
    terms = identity_terms() if terms is None else terms
    home = os.path.expanduser("~")
    text = text.replace(home + "/", "~/").replace(home, "~")
    text = re.sub(r"/Users/[^/\s]+/", "~/", text)
    text = re.sub(r"/Users/[^/\s]*", "~", text)  # another account's home, at the end of a path
    for pattern in SECRETS:
        text = pattern.sub("[SECRET]", text)
    text = EMAIL.sub("[EMAIL]", text)
    text = UUID.sub("[UUID]", text)
    text = IPV4.sub("[IP]", text)
    text = LOCAL_HOST.sub("[HOST]", text)
    for term in terms:
        text = re.sub(re.escape(term), "[REDACTED]", text, flags=re.I)
    return LONG_TOKEN.sub("[SECRET]", text)
