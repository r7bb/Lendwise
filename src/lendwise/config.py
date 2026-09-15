"""Loads config/config.yaml into a plain object with attribute access.

The training modules never hardcode a path or a hyperparameter. They read them
from the object this module returns, so a run is described entirely by the YAML
file and the dataset version it names. Phase 1 logs that same file as a run
artifact, which is what makes a logged run reproducible rather than merely
recorded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# config.py sits at src/lendwise/config.py, so the repository root is three
# levels up. Every relative path in the YAML resolves against it, which keeps a
# run working regardless of the directory it was launched from. The notebook
# could not do this: its paths were relative to src/ and it broke when started
# anywhere else.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.yaml"


class Config(dict):
    """A dict that also answers to attribute access, nested all the way down."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(
                f"no key {name!r} in config; have {sorted(self)}"
            ) from exc
        return Config(value) if isinstance(value, dict) else value

    def path(self, name: str) -> Path:
        """Resolves one of the paths.* entries against the repository root."""
        return REPO_ROOT / self["paths"][name]


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    with open(path) as handle:
        return Config(yaml.safe_load(handle))
