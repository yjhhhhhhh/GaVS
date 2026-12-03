"""Segmented ProPainter border outpainting helper for GaVS.

Pads each 864x480 undistorted frame by 96px on all sides to 1056x672, splits long
sequences into overlapping segments so ProPainter stays within GPU memory, runs
ProPainter per segment with per-segment resume support, and assembles full 1056x672
completed frames while strictly preserving the original central 864x480 region.
"""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image


def build_segment_plan(n_frames: int, max_frames: int = 231, overlap: int = 40, tag: str = "part") -> dict:
    """Split [0, n_frames) into overlapping segments with midpoint stitch cuts."""
    n_frames = int(n_frames)
    max_frames = int(max_frames)
    overlap = int(overlap)
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if not 0 <= overlap < max_frames:
        raise ValueError("overlap must satisfy 0 <= overlap < max_frames")

    step = max_frames - overlap
    starts = []
    start = 0
    while True:
        starts.append(start)
        if start + max_frames >= n_frames:
            break
        start += step
        if start >= n_frames:
            break

    parts = [
        {"name": f"{tag}{i + 1}", "start": st, "end": min(st + max_frames, n_frames)}
        for i, st in enumerate(starts)
    ]

    cuts = []
    for prev, cur in zip(parts, parts[1:]):
        if cur["start"] > prev["end"]:
            raise ValueError(f"Gap between segments {prev} and {cur}")
        cuts.append((prev["end"] + cur["start"]) // 2)

    return {
        "n": n_frames,
        "max_frames": max_frames,
        "overlap": overlap,
        "parts": parts,
        "cuts": cuts,
    }


def segment_owner(plan: dict, frame_idx: int) -> tuple[str, int]:
    """Return (part_name, local_frame_index) responsible for global frame_idx."""
    parts = plan["parts"]
    cuts = plan["cuts"]
    for idx, cut in enumerate(cuts):
        if frame_idx < cut:
            part = parts[idx]
            return part["name"], frame_idx - part["start"]
    part = parts[-1]
    return part["name"], frame_idx - part["start"]


def resolve_propainter_root(propainter_root: Path | None, repo_root: Path) -> Path:
    """Locate a ProPainter checkout containing inference_propainter.py."""
    candidates: list[Path] = []
    if propainter_root is not None:
        candidates.append(Path(propainter_root).resolve())
    else:
        candidates.extend([
            (repo_root / "ProPainter").resolve(),
            (repo_root.parent / "preprocess" / "ProPainter").resolve(),
            (repo_root.parent / "ProPainter").resolve(),
        ])
    for candidate in candidates:
        if (candidate / "inference_propainter.py").is_file():
            return candidate
    searched = ", ".join(str(p) for p in candidates)
    raise RuntimeError(
        f"ProPainter inference_propainter.py not found (searched: {searched}). "
        "Clone ProPainter or pass --propainter-root /path/to/ProPainter."
    )


def _part_output_frames(results_dir: Path, part_name: str) -> list[Path]:
    frames_dir = results_dir / part_name / "frames"
    if not frames_dir.is_dir():
        return []
    return sorted(frames_dir.glob("*.png"))


def build_propainter_command(
    python_exe: str,
    propainter_root: Path,
    part_dir: Path,
    mask_path: Path,
    results_dir: Path,
    width: int,
    height: int,
    mask_dilation: int = 0,
    ref_stride: int = 15,
    neighbor_length: int = 10,
    subvideo_length: int = 20,
    raft_iter: int = 20,
    save_fps: float = 24,
    fp16: bool = True,
) -> list[str]:
    cmd = [
        str(python_exe),
        str(propainter_root / "inference_propainter.py"),
        "--video",
        str(part_dir),
        "--mask",
        str(mask_path),
        "--output",
        str(results_dir),
        "--width",
        str(int(width)),
        "--height",
        str(int(height)),
        "--mask_dilation",
        str(int(mask_dilation)),
        "--ref_stride",
        str(int(ref_stride)),
        "--neighbor_length",
        str(int(neighbor_length)),
        "--subvideo_length",
        str(int(subvideo_length)),
        "--raft_iter",
        str(int(raft_iter)),
        "--save_fps",
        str(max(1, int(round(float(save_fps))))),
        "--save_frames",
    ]
    if fp16:
        cmd.append("--fp16")
    return cmd


def run_propainter_border_inpaint(
    scene_image_paths: list[Path],
    output_dir: Path,
    work_dir: Path,
    repo_root: Path,
    propainter_root: Path | None = None,
    python_exe: str | None = None,
    pad: int = 96,
    pad_mode: str = "reflect",
    max_frames: int = 231,
    overlap: int = 40,
    mask_dilation: int = 0,
    ref_stride: int = 15,
    neighbor_length: int = 10,
    subvideo_length: int = 20,
    raft_iter: int = 20,
    fps: float = 24,
    fp16: bool = True,
    overwrite: bool = False,
) -> dict:
    """Pad, segment, run ProPainter with per-part resume, and assemble 1056x672 frames."""
    if not scene_image_paths:
        raise RuntimeError("No input scene images provided for ProPainter.")

    pp_root = resolve_propainter_root(propainter_root, repo_root)
    py_exe = python_exe or sys.executable

    with Image.open(scene_image_paths[0]) as first:
        orig_w, orig_h = first.size
    padded_w = orig_w + 2 * pad
    padded_h = orig_h + 2 * pad

    pp_work = Path(work_dir) / "propainter"
    parts_dir = pp_work / "parts"
    results_dir = pp_work / "results"
    plan_path = pp_work / "segment_plan.json"
    ring_mask_path = pp_work / "border_ring_mask.png"

    plan = build_segment_plan(len(scene_image_paths), max_frames=max_frames, overlap=overlap)
    pp_work.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Reuse existing segment plan if frame count matches, otherwise rebuild parts cleanly.
    rebuild_parts = True
    if plan_path.is_file():
        try:
            old_plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if old_plan == plan:
                rebuild_parts = False
        except Exception:
            rebuild_parts = True

    if rebuild_parts:
        if parts_dir.exists():
            shutil.rmtree(parts_dir)
        if results_dir.exists():
            shutil.rmtree(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)

    # Create border ring mask: 255 on the outer 96px pad ring, 0 on central 864x480.
    ring_mask = np.full((padded_h, padded_w), 255, dtype=np.uint8)
    ring_mask[pad:pad + orig_h, pad:pad + orig_w] = 0
    Image.fromarray(ring_mask, mode="L").save(ring_mask_path)

    # Prepare padded segment frames (skip existing complete parts when resuming).
    for part in plan["parts"]:
        part_name = part["name"]
        part_dir = parts_dir / part_name
        want = part["end"] - part["start"]
        existing = sorted(part_dir.glob("*.png")) if part_dir.is_dir() else []
        if len(existing) == want and not rebuild_parts:
            continue
        if part_dir.exists():
            shutil.rmtree(part_dir)
        part_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(part["start"], part["end"]):
            src = scene_image_paths[idx]
            with Image.open(src) as img:
                arr = np.asarray(img.convert("RGB"))
            if arr.shape[:2] != (orig_h, orig_w):
                raise RuntimeError(f"Unexpected frame size for {src}: {arr.shape[:2]}, expected {(orig_h, orig_w)}")
            canvas = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode=pad_mode)
            Image.fromarray(canvas).save(part_dir / src.name)

    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    summary = ", ".join(f"{p['name']}[{p['start']}:{p['end']}]" for p in plan["parts"])
    print(f"ProPainter segments ({len(plan['parts'])}): {summary}; cuts={plan['cuts']}", flush=True)

    # Run ProPainter per segment with automatic per-segment resume.
    for part in plan["parts"]:
        part_name = part["name"]
        want = part["end"] - part["start"]
        got_frames = _part_output_frames(results_dir, part_name)
        if len(got_frames) == want:
            print(f"ProPainter {part_name}: reusing {want} completed frames", flush=True)
            continue
        part_out_dir = results_dir / part_name
        if part_out_dir.exists():
            shutil.rmtree(part_out_dir)

        cmd = build_propainter_command(
            python_exe=py_exe,
            propainter_root=pp_root,
            part_dir=parts_dir / part_name,
            mask_path=ring_mask_path,
            results_dir=results_dir,
            width=padded_w,
            height=padded_h,
            mask_dilation=mask_dilation,
            ref_stride=ref_stride,
            neighbor_length=neighbor_length,
            subvideo_length=subvideo_length,
            raft_iter=raft_iter,
            save_fps=fps,
            fp16=fp16,
        )
        print("$ " + shlex.join(cmd), flush=True)
        subprocess.run(cmd, cwd=str(pp_root), check=True)

        got_frames = _part_output_frames(results_dir, part_name)
        if len(got_frames) != want:
            raise RuntimeError(
                f"ProPainter finished {part_name} with {len(got_frames)}/{want} frames in {results_dir / part_name / 'frames'}"
            )

    # Assemble full 1056x672 frames and strictly restore original 864x480 center.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, src_path in enumerate(scene_image_paths):
        dst_path = output_dir / src_path.name
        if dst_path.exists() and not overwrite:
            raise RuntimeError(f"Already exists: {dst_path}; use --overwrite only for pipeline outputs.")
        part_name, local_idx = segment_owner(plan, i)
        comp_path = results_dir / part_name / "frames" / f"{local_idx:04d}.png"
        if not comp_path.is_file():
            raise RuntimeError(f"Missing ProPainter output frame: {comp_path}")
        with Image.open(comp_path) as comp_im:
            comp = np.asarray(comp_im.convert("RGB")).copy()
        if comp.shape != (padded_h, padded_w, 3):
            raise RuntimeError(f"Unexpected ProPainter frame size {comp.shape} for {comp_path}, expected {(padded_h, padded_w, 3)}")
        with Image.open(src_path) as orig_im:
            orig = np.asarray(orig_im.convert("RGB"))
        comp[pad:pad + orig_h, pad:pad + orig_w] = orig
        Image.fromarray(comp).save(dst_path)
        if (i + 1) % 50 == 0 or (i + 1) == len(scene_image_paths):
            print(f"propainter assemble {i + 1}/{len(scene_image_paths)}", flush=True)

    return plan
