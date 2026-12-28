"""Shared lazy optional-dependency helper for confloop.adapters."""

from __future__ import annotations

import importlib
from typing import Any


def _require_optional(pkg: str, extra: str) -> Any:
    try:
        return importlib.import_module(pkg)
    except ImportError as exc:
        raise ImportError(
            f"Optional dependency {pkg!r} is required for this adapter. "
            f'Install it with: pip install "confloop[{extra}]"'
        ) from exc


__all__ = ["_require_optional"]
