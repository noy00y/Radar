"""Where the BIG outputs go: the config's ``storage.root`` (e.g. an external drive), checked before use."""

from __future__ import annotations

import shutil
from pathlib import Path

from .config import load_yaml_with_base


def storage_root(config_path, override=None) -> Path | None:
    """--storage-root override ('none' = off), else storage.root in the config, else None."""
    if override:
        return None if str(override).lower() == "none" else Path(override)
    root = (load_yaml_with_base(Path(config_path)).get("storage") or {}).get("root")
    return Path(root) if root else None


def check_storage(root: Path, need_gb: float) -> float:
    """Fail BEFORE any work if the drive is missing, read-only or too full; returns the free GB."""
    if not root.exists():
        raise SystemExit(f"storage root {root} not found (is the drive plugged in?). Fix storage.root in the "
                         f"config, or pass --storage-root <folder> / --storage-root none")
    probe = root / ".radar_stap_write_test"
    try:
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        raise SystemExit(f"storage root {root} is not writable: {e}")
    free_gb = shutil.disk_usage(root).free / 1e9
    if free_gb < need_gb:
        raise SystemExit(f"storage root {root}: {free_gb:.0f} GB free, about {need_gb:.0f} GB needed. Free space or "
                         f"use another --storage-root")
    return free_gb
