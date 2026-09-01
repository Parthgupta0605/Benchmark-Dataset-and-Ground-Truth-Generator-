from __future__ import annotations

import re

_SPLIT_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NON_WORD = re.compile(r"[^0-9A-Za-z]+")


def local_name(iri: str) -> str:
    for sep in ("#", "/"):
        if sep in iri:
            candidate = iri.rsplit(sep, 1)[-1]
            if candidate:
                return candidate
    return iri


def humanize(name: str) -> str:
    name = name.replace("_", " ").replace("-", " ")
    name = _SPLIT_CAMEL.sub(" ", name)
    parts = [p for p in name.split() if p]
    return " ".join(p if p.isupper() else p[:1].upper() + p[1:] for p in parts)


def slugify(name: str) -> str:
    return _NON_WORD.sub("_", name).strip("_")


def dedupe(name: str, taken: set[str]) -> str:
    if name not in taken:
        return name
    i = 2
    while f"{name} {i}" in taken:
        i += 1
    return f"{name} {i}"
