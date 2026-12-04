"""Loads the YAML policy files in config/ (allow-lists, approvals, limits)."""
from functools import lru_cache

import yaml

from core.settings import ROOT


@lru_cache
def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / "config" / name).read_text()) or {}


def allowlist(agent: str) -> set[str]:
    return set(_load("allowlist.yaml").get(agent) or [])


def approval_required(tool: str) -> bool:
    return tool in set(_load("approvals.yaml").get("require_approval") or [])


def limits() -> dict:
    return _load("limits.yaml")
