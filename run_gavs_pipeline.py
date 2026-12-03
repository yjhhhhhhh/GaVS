#!/usr/bin/env python3
"""Run GaVS preprocessing, training, and evaluation inside one unified run folder.

Default output folder:
    /Data/yanjiahui/results/gavs/gavs_<video_name>_<YYYYMMDD_HHMMSS>/
        dataset/        # preprocessed GaVS scene data
        _pipeline/      # intermediate preprocessing artifacts
        checkpoints/    # finetuned model checkpoints
        depth_scale.json
        visualization/  # final stable_color_gauss.mp4 & numerical_results.json
        wandb/          # offline W&B logs
        .hydra/         # Hydra config snapshot
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

from misc.run_dir import DEFAULT_RESULTS_ROOT, build_run_dir

ROOT = Path(__file__).resolve().parent


def scaled_defaults_for_fps(fps: float) -> dict[str, int | float]:
    """Scale frame-count-based defaults proportionally to 24 FPS."""
    if abs(fps - 24.0) < 1e-6:
        return {
            "match_overlap": 20,
            "motion_stride": 2,
            "inpaint_neighbors": 3,
            "stability_window": 31,
            "stability": 4,
        }
    scale = fps / 24.0
    win = max(3, int(round(31 * scale)))
    if win % 2 == 0:
        win -= 1
    stab = round(4.0 * scale, 2)
    if float(stab).is_integer():
        stab = int(stab)
    return {
        "match_overlap": max(20, int(round(20 * scale))),
        "motion_stride": max(1, int(round(2 * scale))),
        "inpaint_neighbors": max(1, int(round(3 * scale))),
        "stability_window": win,
        "stability": stab,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--video", type=Path, help="Input video file (MP4/MOV)")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(DEFAULT_RESULTS_ROOT),
        help=f"Base folder for gavs_<video_name>_<timestamp> (default: {DEFAULT_RESULTS_ROOT})",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Reuse/specify an explicit unified run folder instead of auto-generating one",
    )
    parser.add_argument("--fps", type=float, default=24, help="Target extraction and export FPS")
    parser.add_argument("--start", default="0", help="Start time in seconds or hh:mm:ss")
    parser.add_argument("--duration", type=float, help="Optional clip duration in seconds")
    parser.add_argument(
        "--mapper",
        choices=("colmap", "colmap-global", "glomap", "pycolmap-global"),
        default="colmap",
        help="colmap: incremental mapper; colmap-global: COLMAP 4.x built-in GLOMAP (global_mapper)",
    )
    parser.add_argument("--matcher", choices=("sequential", "exhaustive"), default="sequential")
    parser.add_argument("--view-graph-calibrator", action="store_true")
    parser.add_argument("--allow-multiple-models", action="store_true")
    parser.add_argument("--sfm-gpu", action="store_true", help="Enable CUDA SIFT for COLMAP")
    parser.add_argument(
        "--camera-model",
        choices=("PINHOLE", "SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"),
        default="PINHOLE",
    )
    parser.add_argument(
        "--mask-method",
        choices=("motion", "maskrcnn", "gsam2", "static", "import"),
        default="motion",
    )
    parser.add_argument("--mask-prompt", help="Text prompt for --mask-method gsam2, e.g. 'water.'")
    parser.add_argument("--gsam2-root", type=Path, default=ROOT / "Grounded-SAM-2")
    parser.add_argument("--gsam2-backend", choices=("auto", "local", "hf"), default="auto")
    parser.add_argument("--sam2-config", help="Optional SAM2 Hydra config path")
    parser.add_argument("--sam2-checkpoint", type=Path, help="Optional local SAM2 checkpoint .pt path")
    parser.add_argument("--sam2-hf-model", default="facebook/sam2.1-hiera-large")
    parser.add_argument("--gsam2-gdino-config", type=Path)
    parser.add_argument("--gsam2-gdino-checkpoint", type=Path)
    parser.add_argument("--gsam2-hf-model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--gsam2-box-threshold", type=float, default=0.30)
    parser.add_argument("--gsam2-text-threshold", type=float, default=0.25)
    parser.add_argument("--gsam2-prompt-frame", type=int, default=0)
    parser.add_argument("--no-gsam2-preview", dest="gsam2_save_annotated", action="store_false", default=True)
    parser.add_argument("--mask-dilate", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mask-source-dir", type=Path)
    parser.add_argument(
        "--inpaint-method",
        choices=("telea", "temporal", "reflect", "propainter", "import"),
        default="temporal",
    )
    parser.add_argument("--propainter-root", type=Path)
    parser.add_argument("--propainter-python")
    parser.add_argument("--pp-max-frames", type=int, default=231)
    parser.add_argument("--pp-overlap", type=int, default=40)
    parser.add_argument("--pp-subvideo-length", type=int, default=20)
    parser.add_argument("--pp-ref-stride", type=int, default=15)
    parser.add_argument("--pp-neighbor-length", type=int, default=10)
    parser.add_argument("--pp-raft-iter", type=int, default=20)
    parser.add_argument("--pp-mask-dilation", type=int, default=0)
    parser.add_argument("--no-pp-fp16", dest="pp_fp16", action="store_false", default=True)
    parser.add_argument("--inpaint-source-dir", type=Path)
    parser.add_argument("--inpaint-mask-source-dir", type=Path)
    parser.add_argument("--match-overlap", type=int, help="Default auto-scales from 20 @ 24 FPS")
    parser.add_argument("--motion-stride", type=int, help="Default auto-scales from 2 @ 24 FPS")
    parser.add_argument("--inpaint-neighbors", type=int, help="Default auto-scales from 3 @ 24 FPS")
    parser.add_argument("--stability-window", type=int, help="Default auto-scales from 31 @ 24 FPS")
    parser.add_argument("--stability", type=float, help="Default auto-scales from 4 @ 24 FPS")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--colmap", default="colmap")
    parser.add_argument("--glomap", default="glomap")
    parser.add_argument("--pretrained-weights", default="./gavs-data/re10k_v2_checkpoints")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--wandb-mode", default="offline", help="WANDB_MODE for train.py")
    parser.add_argument(
        "--preprocess-python",
        default=sys.executable,
        help="Python executable for prepare_video_for_gavs.py (useful if using a separate conda env)",
    )
    parser.add_argument(
        "--train-python",
        default=sys.executable,
        help="Python executable for train.py",
    )
    parser.add_argument("--skip-preprocess", action="store_true", help="Skip preprocessing and train on existing <run-dir>/dataset")
    parser.add_argument("--skip-train", action="store_true", help="Only run preprocessing")
    parser.add_argument("--overwrite", action="store_true", help="Pass --overwrite to prepare_video_for_gavs.py")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved folder and commands without executing")
    parser.add_argument(
        "--extra-train-override",
        action="append",
        default=[],
        help="Additional Hydra override for train.py (can be passed multiple times)",
    )

    args = parser.parse_args(argv)
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be a positive number")
    if not args.skip_preprocess and args.video is None:
        parser.error("--video is required unless --skip-preprocess is set")
    if not args.skip_preprocess and args.mask_method == "gsam2" and not args.mask_prompt:
        parser.error("--mask-prompt is required when using --mask-method gsam2 (e.g. --mask-prompt 'water.')")
    if args.run_dir is None:
        if args.video is None:
            parser.error("Provide --video or --run-dir")
        args.run_dir = build_run_dir(args.video.stem, results_root=args.results_root)
    args.run_dir = args.run_dir.resolve()
    if args.video is not None:
        args.video = args.video.resolve()
    return args


def build_commands(args):
    scaled = scaled_defaults_for_fps(args.fps)
    match_overlap = args.match_overlap if args.match_overlap is not None else scaled["match_overlap"]
    motion_stride = args.motion_stride if args.motion_stride is not None else scaled["motion_stride"]
    inpaint_neighbors = (
        args.inpaint_neighbors if args.inpaint_neighbors is not None else scaled["inpaint_neighbors"]
    )
    stability_window = (
        args.stability_window if args.stability_window is not None else scaled["stability_window"]
    )
    stability = args.stability if args.stability is not None else scaled["stability"]
    if isinstance(stability, float) and stability.is_integer():
        stability = int(stability)

    dataset_dir = args.run_dir / "dataset"
    wandb_dir = args.run_dir / "wandb"

    preprocess_cmd = [
        str(args.preprocess_python),
        str(ROOT / "prepare_video_for_gavs.py"),
        "--run-dir",
        str(args.run_dir),
        "--fps",
        str(int(args.fps) if float(args.fps).is_integer() else args.fps),
        "--start",
        str(args.start),
        "--ffmpeg",
        str(args.ffmpeg),
        "--colmap",
        str(args.colmap),
        "--glomap",
        str(args.glomap),
        "--mapper",
        args.mapper,
        "--matcher",
        args.matcher,
        "--camera-model",
        args.camera_model,
        "--mask-method",
        args.mask_method,
        "--mask-dilate",
        str(args.mask_dilate),
        "--device",
        str(args.device),
        "--inpaint-method",
        args.inpaint_method,
        "--match-overlap",
        str(match_overlap),
        "--motion-stride",
        str(motion_stride),
        "--inpaint-neighbors",
        str(inpaint_neighbors),
        "--pretrained-weights",
        str(args.pretrained_weights),
        "--steps",
        "all",
    ]
    if args.video is not None:
        preprocess_cmd += ["--video", str(args.video)]
    if args.duration is not None:
        preprocess_cmd += ["--duration", str(args.duration)]
    if args.sfm_gpu:
        preprocess_cmd.append("--sfm-gpu")
    if args.view_graph_calibrator:
        preprocess_cmd.append("--view-graph-calibrator")
    if args.allow_multiple_models:
        preprocess_cmd.append("--allow-multiple-models")
    if args.mask_method == "gsam2":
        preprocess_cmd += [
            "--mask-prompt",
            str(args.mask_prompt),
            "--gsam2-root",
            str(args.gsam2_root.resolve()),
            "--gsam2-backend",
            args.gsam2_backend,
            "--sam2-hf-model",
            args.sam2_hf_model,
            "--gsam2-hf-model",
            args.gsam2_hf_model,
            "--gsam2-box-threshold",
            str(args.gsam2_box_threshold),
            "--gsam2-text-threshold",
            str(args.gsam2_text_threshold),
            "--gsam2-prompt-frame",
            str(args.gsam2_prompt_frame),
        ]
        if not args.gsam2_save_annotated:
            preprocess_cmd.append("--no-gsam2-preview")
        if args.sam2_config:
            preprocess_cmd += ["--sam2-config", args.sam2_config]
        if args.sam2_checkpoint is not None:
            preprocess_cmd += ["--sam2-checkpoint", str(args.sam2_checkpoint.resolve())]
        if args.gsam2_gdino_config is not None:
            preprocess_cmd += ["--gsam2-gdino-config", str(args.gsam2_gdino_config.resolve())]
        if args.gsam2_gdino_checkpoint is not None:
            preprocess_cmd += ["--gsam2-gdino-checkpoint", str(args.gsam2_gdino_checkpoint.resolve())]
    if args.inpaint_method == "propainter":
        preprocess_cmd += [
            "--propainter-python",
            str(args.propainter_python or args.preprocess_python),
            "--pp-max-frames",
            str(args.pp_max_frames),
            "--pp-overlap",
            str(args.pp_overlap),
            "--pp-subvideo-length",
            str(args.pp_subvideo_length),
            "--pp-ref-stride",
            str(args.pp_ref_stride),
            "--pp-neighbor-length",
            str(args.pp_neighbor_length),
            "--pp-raft-iter",
            str(args.pp_raft_iter),
            "--pp-mask-dilation",
            str(args.pp_mask_dilation),
        ]
        if args.propainter_root is not None:
            preprocess_cmd += ["--propainter-root", str(args.propainter_root.resolve())]
        if not args.pp_fp16:
            preprocess_cmd.append("--no-pp-fp16")
    if args.mask_source_dir is not None:
        preprocess_cmd += ["--mask-source-dir", str(args.mask_source_dir.resolve())]
    if args.inpaint_source_dir is not None:
        preprocess_cmd += ["--inpaint-source-dir", str(args.inpaint_source_dir.resolve())]
    if args.inpaint_mask_source_dir is not None:
        preprocess_cmd += ["--inpaint-mask-source-dir", str(args.inpaint_mask_source_dir.resolve())]
    if args.overwrite:
        preprocess_cmd.append("--overwrite")

    train_cmd = [
        str(args.train_python),
        str(ROOT / "train.py"),
        "+experiment=layered_gavs_overfit",
        f"hydra.run.dir={args.run_dir}",
        f"dataset.data_path={dataset_dir}",
        f"train.load_weights_folder={args.pretrained_weights}",
        f"train.num_gpus={args.num_gpus}",
        f"dataset.stability_window={stability_window}",
        f"dataset.stability={stability}",
        *args.extra_train_override,
    ]
    train_env = os.environ.copy()
    train_env["WANDB_MODE"] = args.wandb_mode
    train_env["WANDB_DIR"] = str(wandb_dir)
    return preprocess_cmd, train_cmd, train_env


def main(argv=None):
    args = parse_args(argv)
    preprocess_cmd, train_cmd, train_env = build_commands(args)
    print(f"Unified run folder: {args.run_dir}", flush=True)
    if not args.skip_preprocess:
        print("\n[Step 1/2] Preprocess:", flush=True)
        print("$ " + shlex.join(preprocess_cmd), flush=True)
        if not args.dry_run:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(preprocess_cmd, cwd=str(ROOT), check=True)
    if not args.skip_train:
        print("\n[Step 2/2] Train & Evaluate:", flush=True)
        print(
            f"$ WANDB_MODE={shlex.quote(train_env['WANDB_MODE'])} "
            f"WANDB_DIR={shlex.quote(train_env['WANDB_DIR'])} "
            + shlex.join(train_cmd),
            flush=True,
        )
        if not args.dry_run:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            (args.run_dir / "wandb").mkdir(parents=True, exist_ok=True)
            subprocess.run(train_cmd, cwd=str(ROOT), env=train_env, check=True)
    print(f"\nAll outputs stored in: {args.run_dir}", flush=True)
    print(f"Final stabilized video: {args.run_dir / 'visualization' / 'stable_color_gauss.mp4'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Run failed: {exc}", file=sys.stderr)
        sys.exit(1)
