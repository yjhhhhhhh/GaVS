"""Grounded-SAM-2 video segmentation helper for GaVS dynamic foreground masks.

Supports both local GroundingDINO checkpoints (installed from Grounded-SAM-2)
and HuggingFace Transformers GroundingDINO, paired with SAM 2 / SAM 2.1 video
propagation. Produces per-frame binary uint8 masks (white=255 dynamic foreground,
black=0 static background).
"""
from __future__ import annotations

import inspect
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

DEFAULT_SAM2_FALLBACK_DIRS = (
    Path("/Data/yanjiahui/datasets/gavs-data/my_data/dance/checkpoints"),
)
DEFAULT_GDINO_FALLBACK_CKPTS = (
    Path("/Data/yanjiahui/datasets/gavs-data/my_data/dance/gdino_checkpoints/groundingdino_swint_ogc.pth"),
)

DEFAULT_SAM2_CANDIDATES = (
    ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
    ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
    ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
    ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
    ("sam2_hiera_large.pt", "configs/sam2/sam2_hiera_l.yaml"),
    ("sam2_hiera_base_plus.pt", "configs/sam2/sam2_hiera_b+.yaml"),
    ("sam2_hiera_small.pt", "configs/sam2/sam2_hiera_s.yaml"),
    ("sam2_hiera_tiny.pt", "configs/sam2/sam2_hiera_t.yaml"),
)


def normalize_prompt(prompt: str) -> str:
    """GroundingDINO expects lowercase dot-separated labels ending with a period."""
    parts = [part.strip().lower() for part in str(prompt or "").split(".") if part.strip()]
    if not parts:
        raise RuntimeError(
            "--mask-prompt must be a non-empty text prompt for --mask-method gsam2, e.g. --mask-prompt 'water.'"
        )
    return ". ".join(parts) + "."


def resolve_sam2_weights(
    gsam2_root: Path,
    sam2_checkpoint: Path | None,
    sam2_config: str | None,
) -> tuple[Path | None, str]:
    """Resolve local SAM2 checkpoint & Hydra config name, or return (None, config) for HF fallback."""
    if sam2_checkpoint is not None:
        ckpt = Path(sam2_checkpoint).resolve()
        if not ckpt.is_file():
            raise RuntimeError(f"SAM2 checkpoint not found: {ckpt}")
        if sam2_config:
            return ckpt, sam2_config
        for filename, cfg in DEFAULT_SAM2_CANDIDATES:
            if ckpt.name == filename:
                return ckpt, cfg
        return ckpt, "configs/sam2.1/sam2.1_hiera_l.yaml"

    search_dirs = [Path(gsam2_root) / "checkpoints", *DEFAULT_SAM2_FALLBACK_DIRS]
    for ckpt_dir in search_dirs:
        for filename, cfg in DEFAULT_SAM2_CANDIDATES:
            candidate = ckpt_dir / filename
            if candidate.is_file():
                return candidate, sam2_config or cfg
    return None, sam2_config or "configs/sam2.1/sam2.1_hiera_l.yaml"


def resolve_gdino_checkpoint(
    gsam2_root: Path,
    gdino_checkpoint: Path | None,
) -> Path:
    if gdino_checkpoint is not None:
        return Path(gdino_checkpoint).resolve()
    candidates = [
        Path(gsam2_root) / "gdino_checkpoints/groundingdino_swint_ogc.pth",
        *DEFAULT_GDINO_FALLBACK_CKPTS,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def save_mask_preview(
    frame_paths: list[Path],
    masks: list[np.ndarray],
    preview_dir: Path,
    preview_video: Path | None = None,
    ffmpeg: str = "ffmpeg",
    fps: float = 24,
) -> None:
    """Save translucent green overlay frames (and optional preview MP4) for visual QA."""
    preview_dir = Path(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    tint = np.array([40, 230, 120], dtype=np.float32)
    for idx, (frame_path, mask) in enumerate(zip(frame_paths, masks)):
        with Image.open(frame_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        fg = mask > 127
        if fg.any():
            rgb[fg] = rgb[fg] * 0.55 + tint * 0.45
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(preview_dir / f"{idx:05d}.png")

    if preview_video is not None and (shutil.which(ffmpeg) or Path(ffmpeg).is_file()):
        preview_video = Path(preview_video)
        preview_video.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(ffmpeg),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            str(int(fps) if float(fps).is_integer() else fps),
            "-i",
            str(preview_dir / "%05d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(preview_video),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if result.returncode == 0:
            print(f"Grounded-SAM-2 preview saved to {preview_video}", flush=True)
        else:
            print(f"Warning: could not encode Grounded-SAM-2 preview video: {result.stderr.strip()}", flush=True)


def _ensure_gsam2_on_path(gsam2_root: Path) -> None:
    root_str = str(Path(gsam2_root).resolve())
    if Path(root_str).is_dir() and root_str not in sys.path:
        sys.path.insert(0, root_str)


def _detect_boxes_local(
    image_path: Path,
    prompt: str,
    model,
    box_threshold: float,
    text_threshold: float,
    device: str,
):
    import torch
    from torchvision.ops import box_convert
    from grounding_dino.groundingdino.util.inference import load_image, predict

    image_source, image_tensor = load_image(str(image_path))
    predict_kwargs = {
        "model": model,
        "image": image_tensor,
        "caption": prompt,
        "box_threshold": box_threshold,
        "text_threshold": text_threshold,
    }
    if "device" in inspect.signature(predict).parameters:
        predict_kwargs["device"] = device
    boxes, confidences, labels = predict(**predict_kwargs)
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), [], []
    h, w = image_source.shape[:2]
    scaled = boxes.cpu() * torch.tensor([w, h, w, h], dtype=boxes.dtype)
    xyxy = box_convert(boxes=scaled, in_fmt="cxcywh", out_fmt="xyxy").numpy().astype(np.float32)
    return xyxy, [float(s) for s in confidences.cpu().tolist()], list(labels)


def _detect_boxes_hf(
    image_path: Path,
    prompt: str,
    processor,
    model,
    box_threshold: float,
    text_threshold: float,
    device: str,
):
    import torch

    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        inputs = processor(images=rgb, text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        post_fn = processor.post_process_grounded_object_detection
        params = inspect.signature(post_fn).parameters
        kwargs = {"text_threshold": text_threshold, "target_sizes": [rgb.size[::-1]]}
        if "threshold" in params:
            kwargs["threshold"] = box_threshold
        else:
            kwargs["box_threshold"] = box_threshold
        result = post_fn(outputs, inputs.input_ids, **kwargs)[0]

    boxes = result["boxes"].detach().cpu().numpy().astype(np.float32)
    scores = [float(s) for s in result["scores"].detach().cpu().tolist()]
    labels = list(result.get("text_labels", result.get("labels", [])))
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), [], []
    return boxes, scores, labels


def _load_grounding_detector(
    backend: str,
    gsam2_root: Path,
    gdino_config: Path | None,
    gdino_checkpoint: Path | None,
    hf_model_id: str,
    device: str,
):
    default_cfg = gsam2_root / "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    cfg_path = Path(gdino_config).resolve() if gdino_config else default_cfg
    ckpt_path = resolve_gdino_checkpoint(gsam2_root, gdino_checkpoint)

    chosen = backend
    if chosen == "auto":
        if cfg_path.is_file() and ckpt_path.is_file():
            try:
                import grounding_dino.groundingdino.util.inference  # noqa: F401
                chosen = "local"
            except ImportError:
                chosen = "hf"
        else:
            chosen = "hf"

    if chosen == "local":
        if not cfg_path.is_file() or not ckpt_path.is_file():
            raise RuntimeError(
                f"Local GroundingDINO files missing (config={cfg_path}, checkpoint={ckpt_path}). "
                "Download gdino_checkpoints or use --gsam2-backend hf."
            )
        try:
            from grounding_dino.groundingdino.util.inference import load_model
        except ImportError as exc:
            raise RuntimeError(
                "Cannot import local grounding_dino from Grounded-SAM-2. "
                "Install it (`pip install --no-build-isolation -e Grounded-SAM-2/grounding_dino`) "
                "or use --gsam2-backend hf."
            ) from exc
        print(f"Grounded-SAM-2 detector: local GroundingDINO ({ckpt_path.name})", flush=True)
        model = load_model(model_config_path=str(cfg_path), model_checkpoint_path=str(ckpt_path), device=device)
        return "local", lambda image_path, prompt, bt, tt: _detect_boxes_local(image_path, prompt, model, bt, tt, device)

    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace GroundingDINO backend requires `transformers` (`pip install transformers`). "
            "Alternatively install local GroundingDINO and use --gsam2-backend local."
        ) from exc
    print(f"Grounded-SAM-2 detector: HuggingFace ({hf_model_id})", flush=True)
    processor = AutoProcessor.from_pretrained(hf_model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(hf_model_id).to(device).eval()
    return "hf", lambda image_path, prompt, bt, tt: _detect_boxes_hf(image_path, prompt, processor, model, bt, tt, device)


def generate_gsam2_masks(
    frame_paths: list[Path],
    prompt: str,
    gsam2_root: Path,
    device: str = "cuda:0",
    backend: str = "auto",
    sam2_config: str | None = None,
    sam2_checkpoint: Path | None = None,
    sam2_hf_model: str = "facebook/sam2.1-hiera-large",
    gdino_config: Path | None = None,
    gdino_checkpoint: Path | None = None,
    gdino_hf_model: str = "IDEA-Research/grounding-dino-tiny",
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
    prompt_frame: int = 0,
    preview_dir: Path | None = None,
    preview_video: Path | None = None,
    ffmpeg: str = "ffmpeg",
    fps: float = 24,
) -> list[np.ndarray]:
    """Run GroundingDINO + SAM 2 video tracking and return binary uint8 masks per frame."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for --mask-method gsam2.") from exc

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for Grounded-SAM-2. Pass --device cpu or run on a GPU machine.")

    norm_prompt = normalize_prompt(prompt)
    _ensure_gsam2_on_path(gsam2_root)

    try:
        from sam2.build_sam import build_sam2_video_predictor, build_sam2_video_predictor_hf
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot import `sam2` (checked {gsam2_root}). Install Grounded-SAM-2 (`pip install -e Grounded-SAM-2`) "
            "or pass --gsam2-root /path/to/Grounded-SAM-2."
        ) from exc

    if not 0 <= prompt_frame < len(frame_paths):
        raise RuntimeError(f"--gsam2-prompt-frame {prompt_frame} out of range for {len(frame_paths)} frames.")

    _, detect_fn = _load_grounding_detector(
        backend=backend,
        gsam2_root=gsam2_root,
        gdino_config=gdino_config,
        gdino_checkpoint=gdino_checkpoint,
        hf_model_id=gdino_hf_model,
        device=device,
    )

    ckpt_path, cfg_name = resolve_sam2_weights(gsam2_root, sam2_checkpoint, sam2_config)
    if ckpt_path is not None:
        print(f"SAM2 video predictor: local ({ckpt_path.name}, {cfg_name})", flush=True)
        video_predictor = build_sam2_video_predictor(cfg_name, str(ckpt_path), device=device)
    else:
        print(f"SAM2 video predictor: HuggingFace ({sam2_hf_model})", flush=True)
        video_predictor = build_sam2_video_predictor_hf(sam2_hf_model, device=device)

    with Image.open(frame_paths[0]) as first:
        width, height = first.size

    # SAM2 video_predictor.init_state requires a folder of JPEG frames named 00000.jpg, ...
    with tempfile.TemporaryDirectory(prefix="gavs-gsam2-jpg-") as tmp_dir:
        jpg_dir = Path(tmp_dir)
        jpg_paths = []
        for idx, png_path in enumerate(frame_paths):
            jpg_path = jpg_dir / f"{idx:05d}.jpg"
            with Image.open(png_path) as img:
                img.convert("RGB").save(jpg_path, format="JPEG", quality=95)
            jpg_paths.append(jpg_path)

        # Try the requested prompt_frame first; if nothing is detected, scan periodic keyframes.
        candidate_indices = [prompt_frame]
        stride = max(1, len(frame_paths) // 12)
        for idx in range(0, len(frame_paths), stride):
            if idx not in candidate_indices:
                candidate_indices.append(idx)

        ann_frame_idx = None
        boxes = np.zeros((0, 4), dtype=np.float32)
        scores: list[float] = []
        labels: list[str] = []
        for idx in candidate_indices:
            boxes, scores, labels = detect_fn(jpg_paths[idx], norm_prompt, box_threshold, text_threshold)
            if len(boxes) > 0:
                ann_frame_idx = idx
                break

        if ann_frame_idx is None or len(boxes) == 0:
            raise RuntimeError(
                f"GroundingDINO found 0 boxes for prompt '{norm_prompt}' "
                f"(box_threshold={box_threshold}, text_threshold={text_threshold}). "
                "Try lowering --gsam2-box-threshold (e.g. 0.2) or adjusting --mask-prompt."
            )

        print(
            f"Grounded-SAM-2 detected {len(boxes)} region(s) on frame {ann_frame_idx:05d} "
            f"for '{norm_prompt}': labels={labels}, scores={[round(s, 3) for s in scores]}",
            flush=True,
        )

        use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
        autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else _NullContext()

        with torch.inference_mode(), autocast_ctx:
            inference_state = video_predictor.init_state(
                video_path=str(jpg_dir),
                offload_video_to_cpu=True,
            )
            for obj_id, box in enumerate(boxes, start=1):
                video_predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=ann_frame_idx,
                    obj_id=obj_id,
                    box=box,
                )

            per_frame_masks: list[np.ndarray] = [np.zeros((height, width), dtype=np.uint8) for _ in frame_paths]

            def collect(reverse: bool):
                for out_frame_idx, _obj_ids, out_mask_logits in video_predictor.propagate_in_video(
                    inference_state,
                    start_frame_idx=ann_frame_idx,
                    reverse=reverse,
                ):
                    if out_mask_logits is None or len(out_mask_logits) == 0:
                        continue
                    combined = (out_mask_logits > 0.0).any(dim=0).squeeze(0).cpu().numpy()
                    if combined.shape != (height, width):
                        combined = np.asarray(
                            Image.fromarray(combined.astype(np.uint8) * 255).resize((width, height), Image.NEAREST)
                        ) > 127
                    per_frame_masks[out_frame_idx] = np.maximum(
                        per_frame_masks[out_frame_idx],
                        combined.astype(np.uint8) * 255,
                    )

            collect(reverse=False)
            if ann_frame_idx > 0:
                collect(reverse=True)

    avg_cov = float(np.mean([(m > 0).mean() for m in per_frame_masks])) * 100.0
    print(f"Grounded-SAM-2 average foreground mask coverage: {avg_cov:.1f}%", flush=True)
    if avg_cov > 75.0:
        print(
            "Warning: dynamic mask covers >75% of the frame; COLMAP may struggle if too little static background remains.",
            flush=True,
        )
    if preview_dir is not None:
        save_mask_preview(
            frame_paths=frame_paths,
            masks=per_frame_masks,
            preview_dir=preview_dir,
            preview_video=preview_video,
            ffmpeg=ffmpeg,
            fps=fps,
        )
    return per_frame_masks


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
