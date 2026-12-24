"""Read config/config.yaml and resolve paths relative to the repository."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = REPO_ROOT / "config" / "config.yaml") -> dict:
    """Return the project config as a dict."""
    with open(path) as fh:
        return yaml.safe_load(fh)


def repo_path(relative: str | Path) -> Path:
    """Turn a path from the config into an absolute path."""
    return REPO_ROOT / relative
