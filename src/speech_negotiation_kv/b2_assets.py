"""Path helpers used by B2 scheduling, separate from generation contracts."""
from pathlib import Path


def parent_asset_path(parent_run: str | Path, relative_path: str | Path) -> Path:
    """Resolve prepared assets from the project checkout that owns the parent run.

    A run directory follows `<project>/runs/<run_id>`. The B2 source itself can
    live in an isolated checkout while reusing those already-prepared assets.
    """
    run = Path(parent_run).expanduser().resolve()
    return run.parents[1] / Path(relative_path)
