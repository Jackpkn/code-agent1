"""
Utility helpers for the my_agent package.

These helpers are dependency-light and safe to import from tools or agents.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional


# ---------------------------
# Path helpers
# ---------------------------

def ensure_directory(path: str | os.PathLike[str]) -> Path:
    """Create directory if missing and return Path.

    Never raises if the directory already exists.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_join(base: str | os.PathLike[str], *parts: str) -> Path:
    """Join path parts and ensure result stays within base directory."""
    base_path = Path(base).resolve()
    target = (base_path.joinpath(*parts)).resolve()
    target.relative_to(base_path)  # raises ValueError if escaping
    return target


# ---------------------------
# Text helpers
# ---------------------------

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def slugify(value: str, max_len: int = 80) -> str:
    """Convert string into a URL/filename safe slug.

    - Lowercases
    - Replaces non-alphanumerics with '-'
    - Trims duplicate separators and length
    """
    value = value.lower().strip()
    value = _NON_ALNUM_RE.sub("-", value)
    value = re.sub(r"-+", "-", value).strip("-")
    return value[:max_len]


def indent(text: str, spaces: int = 2) -> str:
    """Indent every line by a fixed number of spaces."""
    prefix = " " * spaces
    return "\n".join(prefix + line if line else line for line in text.splitlines())


# ---------------------------
# JSON helpers
# ---------------------------


def read_json(path: str | os.PathLike[str]) -> Any:
    """Read JSON from a file with UTF-8 encoding."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | os.PathLike[str], data: Any, *, pretty: bool = True) -> None:
    """Write JSON to a file atomically, creating parent dirs if needed."""
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path_obj.with_suffix(path_obj.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2 if pretty else None)
        if pretty:
            f.write("\n")
    os.replace(tmp_path, path_obj)


# ---------------------------
# Small data helpers
# ---------------------------


def pick(mapping: Mapping[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    """Return a new dict with only selected keys present in mapping."""
    return {k: mapping[k] for k in keys if k in mapping}


def compact_dict(d: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy without None values."""
    return {k: v for k, v in d.items() if v is not None}


# ---------------------------
# Simple timing helper
# ---------------------------


@dataclass
class Timer:
    """Lightweight timer context manager.

    Usage:
        with Timer() as t:
            ...
        print(t.elapsed_ms)
    """

    _start_ns: Optional[int] = None
    _end_ns: Optional[int] = None

    def __enter__(self) -> "Timer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[override]
        self.stop()

    def start(self) -> None:
        self._start_ns = os.times_ns() if hasattr(
            os, "times_ns") else int(os.times()[4] * 1e9)
        self._end_ns = None

    def stop(self) -> None:
        self._end_ns = os.times_ns() if hasattr(
            os, "times_ns") else int(os.times()[4] * 1e9)

    @property
    def elapsed_ms(self) -> float:
        if self._start_ns is None:
            return 0.0
        end = self._end_ns if self._end_ns is not None else (
            os.times_ns() if hasattr(
                os, "times_ns") else int(os.times()[4] * 1e9)
        )
        return (end - self._start_ns) / 1_000_000.0
