"""Load the project configuration so no script hard-codes a path."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = REPO_ROOT / "config" / "config.yaml") -> dict:
    """Read config/config.yaml and return it as a dict.

    Relative paths in the file are interpreted relative to the repository root;
    use :func:`repo_path` to turn them into absolute paths.
    """
    with open(path) as fh:
        return yaml.safe_load(fh)


def repo_path(relative: str | Path) -> Path:
    """Return an absolute path for a path given relative to the repository root."""
    return REPO_ROOT / relative
