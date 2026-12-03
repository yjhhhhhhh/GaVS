from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

DEFAULT_RESULTS_ROOT = "/Data/yanjiahui/results/gavs"


def sanitize_video_name(name: str) -> str:
    """Keep folder names filesystem-, shell-, and Hydra-safe while preserving Unicode letters."""
    cleaned = re.sub(r"[^\w\-]+", "_", str(name).strip()).strip("_")
    return cleaned or "video"


def format_timestamp(now: datetime | None = None) -> str:
    return (now or datetime.now()).strftime("%Y%m%d_%H%M%S")


def build_run_dir(
    video_name: str,
    results_root: str | Path = DEFAULT_RESULTS_ROOT,
    timestamp: str | None = None,
) -> Path:
    stem = sanitize_video_name(video_name)
    ts = timestamp or format_timestamp()
    return Path(results_root) / f"gavs_{stem}_{ts}"


def resolve_run_dir_from_data_path(
    data_path: str | Path | None,
    timestamp: str | None = None,
    results_root: str | Path = DEFAULT_RESULTS_ROOT,
) -> str:
    """Reuse an existing gavs_<name>_<time> run dir when data_path ends with /dataset."""
    raw = str(data_path or "").strip()
    if raw:
        path = Path(raw)
        if path.name == "dataset" and path.parent.name.startswith("gavs_"):
            return str(path.parent)
        scene_name = path.name
    else:
        scene_name = "scene"
    return str(build_run_dir(scene_name, results_root=results_root, timestamp=timestamp))


def register_hydra_resolvers() -> None:
    """Register the OmegaConf resolver used by configs/hydra/defaults.yaml."""
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver(
        "gavs_run_dir",
        lambda data_path, timestamp, results_root=DEFAULT_RESULTS_ROOT: resolve_run_dir_from_data_path(
            data_path=data_path,
            timestamp=timestamp,
            results_root=results_root,
        ),
        replace=True,
    )
