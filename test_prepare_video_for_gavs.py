"""Contract checks for the NEW video preprocessor; no GaVS source is changed.

Run: python -m unittest test_prepare_video_for_gavs -v
Optionally set GAVS_TEST_COLMAP and GAVS_TEST_FFMPEG to executable paths to
exercise the real programs. Test data is created in temporary directories.
"""
import contextlib
import io
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import prepare_video_for_gavs as pipeline


class PipelineContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="gavs-preprocess-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def args(self, *extra):
        return pipeline.parse_args(["--output-dir", str(self.root / "scene"), *extra])

    def raw_model(self, args):
        """Known nontrivial poses with unsorted image IDs and sparse point IDs."""
        model = pipeline.colmap_io()
        camera = model.Camera(9, "PINHOLE", 864, 480, np.array([620., 625., 432., 240.]))
        images = {}
        point_ids = np.arange(17, 17 + 12 * 19, 19, dtype=np.int64)
        xyz = np.column_stack((np.linspace(-.8, .8, 12), np.linspace(-.4, .4, 12),
                               np.linspace(3., 6., 12)))
        ids = np.arange(64, 0, -1) * 7
        for i, image_id in enumerate(ids):
            name = f"{i:05d}.png"
            rgb = np.zeros((480, 864, 3), np.uint8)
            rgb[..., 0] = i * 3
            rgb[80:400, 100:700, 1] = 120
            pipeline.save_array(args.frames_dir / name, rgb, False)
            mask = np.zeros((480, 864), np.uint8)
            mask[160:240, 300:350] = 255
            pipeline.save_array(args.masks_dir / name, mask, False)
            angle = .04 * np.sin(i / 9)
            qvec = np.array([np.cos(angle / 2), 0., np.sin(angle / 2), 0.])
            tvec = np.array([.15 * np.cos(i / 11), .01 * i / 64, 0.])
            camera_xyz = xyz @ model.qvec2rotmat(qvec).T + tvec
            xys = camera_xyz[:, :2] / camera_xyz[:, 2:] * camera.params[:2] + camera.params[2:]
            images[int(image_id)] = model.Image(int(image_id), qvec, tvec, 9, name, xys, point_ids.copy())
        points = {int(pid): model.Point3D(int(pid), position, np.array([120, 80, 20], np.uint8),
                  0., ids.astype(np.int32), np.full(64, index, dtype=np.int32))
                  for index, (pid, position) in enumerate(zip(point_ids, xyz))}
        raw = args.sparse_dir / "0"
        raw.mkdir(parents=True)
        model.write_model({9: camera}, images, points, str(raw), ".bin")
        return model, images, points

    def test_geometry_metadata_and_completion_match_original_loader_contract(self):
        args = self.args("--inpaint-method", "reflect", "--metadata-path", str(self.root / "external/meta.json"),
                         "--inpainted-images-dir", str(self.root / "external/completed"),
                         "--inpainted-masks-dir", str(self.root / "external/masks"))
        model, old_images, _ = self.raw_model(args)
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.prepare_geometry(args)
            pipeline.export_metadata(args)
            pipeline.generate_inpainted_images(args)
            pipeline.generate_inpainted_masks(args)
            pipeline.assemble_scene(args)
            pipeline.validate_scene(args)
        cameras, images, points = model.read_model(str(args.scene_sparse), ".bin")
        self.assertEqual(list(sorted(images)), list(range(1, 65)))
        self.assertEqual(list(sorted(points)), list(range(1, 13)))
        self.assertEqual(cameras[1].model, "PINHOLE")
        for i in range(64):
            name = f"{i:05d}.png"
            im = images[i + 1]
            old = next(im for im in old_images.values() if im.name == name)
            np.testing.assert_allclose(im.qvec, old.qvec)
            np.testing.assert_allclose(im.tvec, old.tvec)
            np.testing.assert_array_equal(im.point3D_ids, np.arange(1, 13))
        for point in points.values():
            np.testing.assert_array_equal(point.image_ids, np.arange(1, 65))
            for image_id, index in zip(point.image_ids, point.point2D_idxs):
                self.assertEqual(images[int(image_id)].point3D_ids[int(index)], point.id)
        # Original GaVS blindly lists the image folder; validation must reject extras.
        (args.output_dir / "inpainted/images/not_an_image.txt").touch()
        with self.assertRaisesRegex(RuntimeError, "exactly the matching PNG"):
            pipeline.validate_scene(args)

    def test_undistortion_updates_focal_lengths_and_never_samples_missing_border(self):
        K = np.array([[650., 0., 450.], [0., 655., 230.], [0., 0., 1.]])
        target, mx, my, zoom = pipeline.undistortion_map(K, np.array([.16, -.01, 0., 0., 0.]))
        self.assertGreater(zoom, 1.)
        self.assertTrue(np.isfinite(mx).all() and np.isfinite(my).all())
        self.assertTrue(mx.min() >= 0 and mx.max() <= 863 and my.min() >= 0 and my.max() <= 479)
        np.testing.assert_allclose(target.diagonal()[:2], K.diagonal()[:2] * zoom)
        np.testing.assert_array_equal(target[:2, 2], [432., 240.])

    def test_cannot_mix_masks_and_frames_or_override_import_source(self):
        shared = str(self.root / "shared")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("--frames-dir", shared, "--masks-dir", shared)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("--mask-source-dir", shared, "--masks-dir", shared, "--overwrite")

    def test_reconstruct_passes_image_path_not_input_path_to_mapper(self):
        args = self.args("--colmap", "colmap")
        rgb = np.zeros((480, 864, 3), np.uint8)
        mask = np.zeros((480, 864), np.uint8)
        pipeline.save_array(args.frames_dir / "00000.png", rgb, False)
        pipeline.save_array(args.masks_dir / "00000.png", mask, False)

        recorded = []

        def fake_run(cmd, **kwargs):
            if "-h" in cmd:
                if cmd[1] == "feature_extractor":
                    out = "--FeatureExtraction.use_gpu arg (=1)"
                elif cmd[1] == "sequential_matcher":
                    out = "--FeatureMatching.use_gpu arg (=1)"
                elif cmd[1] == "mapper":
                    # Real colmap mapper -h lists BOTH --input_path (existing model) and --image_path.
                    out = "--database_path arg\n--image_path arg\n--input_path arg\n--output_path arg\n"
                else:
                    out = ""
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            recorded.append([str(part) for part in cmd])
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(pipeline.shutil, "which", return_value="/usr/bin/colmap"), \
             patch.object(pipeline.subprocess, "run", side_effect=fake_run), \
             contextlib.redirect_stdout(io.StringIO()):
            pipeline.reconstruct_scene(args)

        mapper_cmd = recorded[-1]
        self.assertEqual(mapper_cmd[:2], ["colmap", "mapper"])
        self.assertIn("--image_path", mapper_cmd)
        self.assertNotIn("--input_path", mapper_cmd)
        self.assertEqual(mapper_cmd[mapper_cmd.index("--image_path") + 1], str(args.frames_dir))

    def test_reconstruct_colmap_global_mapper_and_exhaustive_matcher(self):
        args = self.args(
            "--colmap", "colmap",
            "--mapper", "colmap-global",
            "--matcher", "exhaustive",
            "--view-graph-calibrator",
            "--sfm-gpu",
        )
        rgb = np.zeros((480, 864, 3), np.uint8)
        mask = np.zeros((480, 864), np.uint8)
        pipeline.save_array(args.frames_dir / "00000.png", rgb, False)
        pipeline.save_array(args.masks_dir / "00000.png", mask, False)

        recorded = []

        def fake_run(cmd, **kwargs):
            if "-h" in cmd:
                if cmd[1] == "feature_extractor":
                    out = "--FeatureExtraction.use_gpu arg (=1)"
                elif cmd[1] == "exhaustive_matcher":
                    out = "--FeatureMatching.use_gpu arg (=1)"
                elif cmd[1] == "global_mapper":
                    out = "--database_path arg\n--image_path arg\n--output_path arg\n"
                else:
                    out = ""
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            recorded.append([str(part) for part in cmd])
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(pipeline.shutil, "which", return_value="/usr/bin/colmap"), \
             patch.object(pipeline.subprocess, "run", side_effect=fake_run), \
             contextlib.redirect_stdout(io.StringIO()):
            pipeline.reconstruct_scene(args)

        subcmds = [cmd[:2] for cmd in recorded]
        self.assertEqual(subcmds, [
            ["colmap", "feature_extractor"],
            ["colmap", "exhaustive_matcher"],
            ["colmap", "view_graph_calibrator"],
            ["colmap", "global_mapper"],
        ])
        gm_cmd = recorded[-1]
        self.assertIn("--image_path", gm_cmd)
        self.assertEqual(gm_cmd[gm_cmd.index("--image_path") + 1], str(args.frames_dir))
        self.assertNotIn("--Mapper.multiple_models", gm_cmd)

    def test_default_unified_run_dir_layout_and_hydra_resolver(self):
        from misc.run_dir import DEFAULT_RESULTS_ROOT, build_run_dir, resolve_run_dir_from_data_path, sanitize_video_name
        import run_gavs_pipeline as launcher

        self.assertEqual(DEFAULT_RESULTS_ROOT, "/Data/yanjiahui/results/gavs")
        self.assertEqual(sanitize_video_name("测试视频 (60fps).mp4".replace(".mp4", "")), "测试视频_60fps")

        # Auto run-dir when only --video is passed
        args = pipeline.parse_args([
            "--video", str(self.root / "my clip (1).mp4"),
            "--results-root", str(self.root / "results_gavs"),
        ])
        self.assertIsNotNone(args.run_dir)
        self.assertEqual(args.run_dir.parent, (self.root / "results_gavs").resolve())
        self.assertRegex(args.run_dir.name, r"^gavs_my_clip_1_\d{8}_\d{6}$")
        self.assertEqual(args.output_dir, args.run_dir / "dataset")
        self.assertEqual(args.work_dir, args.run_dir / "_pipeline")

        # Hydra resolver reuses the exact unified folder when data_path is <run_dir>/dataset
        reused = resolve_run_dir_from_data_path(args.output_dir, timestamp="20261203_171500",
                                                results_root=self.root / "results_gavs")
        self.assertEqual(Path(reused), args.run_dir)

        # Hydra resolver creates gavs_<scene>_<time> under results_root for standalone datasets
        standalone = resolve_run_dir_from_data_path("./gavs-data/dataset/dynamic_dance",
                                                    timestamp="20261203_171500",
                                                    results_root=self.root / "results_gavs")
        self.assertEqual(Path(standalone), self.root / "results_gavs" / "gavs_dynamic_dance_20261203_171500")

        # Launcher builds unified commands and scales 60 FPS parameters automatically
        run_args = launcher.parse_args([
            "--video", str(self.root / "demo60.mp4"),
            "--results-root", str(self.root / "results_gavs"),
            "--fps", "60",
        ])
        preprocess_cmd, train_cmd, train_env = launcher.build_commands(run_args)
        self.assertRegex(run_args.run_dir.name, r"^gavs_demo60_\d{8}_\d{6}$")
        self.assertIn(str(run_args.run_dir), preprocess_cmd)
        self.assertIn(f"hydra.run.dir={run_args.run_dir}", train_cmd)
        self.assertIn(f"dataset.data_path={run_args.run_dir / 'dataset'}", train_cmd)
        self.assertIn("dataset.stability_window=77", train_cmd)
        self.assertIn("dataset.stability=10", train_cmd)
        self.assertEqual(train_env["WANDB_DIR"], str(run_args.run_dir / "wandb"))

    def test_gsam2_cli_validation_prompt_normalization_and_mask_saving(self):
        from misc.gsam2_masks import normalize_prompt, resolve_sam2_weights
        import run_gavs_pipeline as launcher

        self.assertEqual(normalize_prompt("Water"), "water.")
        self.assertEqual(normalize_prompt(" water . person "), "water. person.")

        # Missing --mask-prompt must fail cleanly
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("--mask-method", "gsam2")

        # Auto-detect local SAM2 checkpoint matching config name
        fake_root = self.root / "Grounded-SAM-2"
        (fake_root / "checkpoints").mkdir(parents=True)
        ckpt = fake_root / "checkpoints" / "sam2.1_hiera_base_plus.pt"
        ckpt.write_bytes(b"stub")
        resolved_ckpt, resolved_cfg = resolve_sam2_weights(fake_root, None, None)
        self.assertEqual(resolved_ckpt, ckpt)
        self.assertEqual(resolved_cfg, "configs/sam2.1/sam2.1_hiera_b+.yaml")

        # Verify generate_dynamic_masks dispatches to gsam2 and writes binary masks
        args = self.args("--mask-method", "gsam2", "--mask-prompt", "water.", "--mask-dilate", "0")
        for i in range(3):
            pipeline.save_array(args.frames_dir / f"{i:05d}.png", np.zeros((480, 864, 3), np.uint8), False)
        fake_masks = [np.zeros((480, 864), np.uint8) for _ in range(3)]
        for m in fake_masks:
            m[200:400, 100:600] = 255
        with patch("misc.gsam2_masks.generate_gsam2_masks", return_value=fake_masks) as mocked, \
             contextlib.redirect_stdout(io.StringIO()):
            pipeline.generate_dynamic_masks(args)
        mocked.assert_called_once()
        self.assertEqual(mocked.call_args.kwargs["prompt"], "water.")
        for i in range(3):
            saved = pipeline.read_mask(args.masks_dir / f"{i:05d}.png", (864, 480))
            np.testing.assert_array_equal(saved, fake_masks[i])

        # Verify launcher forwards gsam2 flags for 59.94 FPS water video
        run_args = launcher.parse_args([
            "--video", str(self.root / "C1094.MP4"),
            "--results-root", str(self.root / "results_gavs"),
            "--fps", "59.94",
            "--mask-method", "gsam2",
            "--mask-prompt", "water.",
        ])
        preprocess_cmd, train_cmd, _ = launcher.build_commands(run_args)
        self.assertIn("--mask-method", preprocess_cmd)
        self.assertEqual(preprocess_cmd[preprocess_cmd.index("--mask-method") + 1], "gsam2")
        self.assertEqual(preprocess_cmd[preprocess_cmd.index("--mask-prompt") + 1], "water.")
        self.assertIn("dataset.stability_window=77", train_cmd)
        self.assertIn("dataset.stability=9.99", train_cmd)

    def test_propainter_segmentation_resume_full_padded_assembly_and_preview(self):
        from misc.gsam2_masks import save_mask_preview
        from misc.propainter_inpaint import build_segment_plan, segment_owner
        import run_gavs_pipeline as launcher

        # Verify segment plans match expected cuts and full coverage
        p_single = build_segment_plan(120, max_frames=231, overlap=40)
        self.assertEqual(len(p_single["parts"]), 1)
        self.assertEqual(p_single["cuts"], [])

        p_421 = build_segment_plan(421, max_frames=231, overlap=40)
        self.assertEqual([(p["start"], p["end"]) for p in p_421["parts"]], [(0, 231), (191, 421)])
        self.assertEqual(p_421["cuts"], [211])
        self.assertEqual(segment_owner(p_421, 210), ("part1", 210))
        self.assertEqual(segment_owner(p_421, 211), ("part2", 20))
        self.assertEqual(segment_owner(p_421, 420), ("part2", 229))

        # End-to-end mocked ProPainter run with 6 frames split into 2 segments (max=4, overlap=2)
        fake_pp = self.root / "ProPainter"
        fake_pp.mkdir()
        (fake_pp / "inference_propainter.py").write_text("# stub\n", encoding="utf-8")

        args = self.args(
            "--inpaint-method", "propainter",
            "--propainter-root", str(fake_pp),
            "--pp-max-frames", "4",
            "--pp-overlap", "2",
            "--overwrite",
        )
        originals = []
        for i in range(6):
            rgb = np.full((480, 864, 3), i * 30, dtype=np.uint8)
            originals.append(rgb)
            pipeline.save_array(args.scene_images / f"{i:05d}.png", rgb, True)
            mask = np.zeros((480, 864), dtype=np.uint8)
            mask[100:150, 200:260] = 255
            pipeline.save_array(args.scene_masks / f"{i:05d}.png", mask, True)

        called_parts = []

        def fake_pp_run(cmd, cwd=None, check=False):
            part_dir = Path(cmd[cmd.index("--video") + 1])
            out_root = Path(cmd[cmd.index("--output") + 1])
            part_name = part_dir.name
            called_parts.append(part_name)
            frames_out = out_root / part_name / "frames"
            frames_out.mkdir(parents=True, exist_ok=True)
            # Mark each part with a distinct border value (111 for part1, 222 for part2)
            # and intentionally perturb the center to verify strict center restoration.
            fill_val = 111 if part_name == "part1" else 222
            for local_idx, _ in enumerate(sorted(part_dir.glob("*.png"))):
                fake_comp = np.full((672, 1056, 3), fill_val, dtype=np.uint8)
                Image.fromarray(fake_comp).save(frames_out / f"{local_idx:04d}.png")
            return subprocess.CompletedProcess(cmd, 0)

        with patch("misc.propainter_inpaint.subprocess.run", side_effect=fake_pp_run), \
             contextlib.redirect_stdout(io.StringIO()):
            pipeline.generate_inpainted_images(args)
            pipeline.generate_inpainted_masks(args)

        self.assertEqual(called_parts, ["part1", "part2"])
        # Re-running must reuse completed parts without invoking ProPainter again
        with patch("misc.propainter_inpaint.subprocess.run", side_effect=fake_pp_run), \
             contextlib.redirect_stdout(io.StringIO()):
            pipeline.generate_inpainted_images(args)
        self.assertEqual(called_parts, ["part1", "part2"])

        # Verify full 1056x672 outputs, exact midpoint cut (cut=3), and preserved 864x480 center
        for i in range(6):
            comp = pipeline.read_rgb(args.inpainted_images_dir / f"{i:05d}.png")
            self.assertEqual(comp.shape, (672, 1056, 3))
            np.testing.assert_array_equal(comp[96:576, 96:960], originals[i])
            expected_border = 111 if i < 3 else 222
            self.assertEqual(int(comp[0, 0, 0]), expected_border)
            comp_mask = pipeline.read_mask(args.inpainted_masks_dir / f"{i:05d}.png", (1056, 672))
            self.assertEqual(comp_mask.shape, (672, 1056))
            self.assertEqual(int(comp_mask[0, 0]), 0)
            self.assertEqual(int(comp_mask[96 + 120, 96 + 220]), 255)

        # Verify preview helper creates tinted overlay frames
        preview_dir = self.root / "preview"
        save_mask_preview(
            [args.scene_images / "00000.png"],
            [pipeline.read_mask(args.scene_masks / "00000.png", (864, 480))],
            preview_dir=preview_dir,
            preview_video=None,
        )
        overlay = pipeline.read_rgb(preview_dir / "00000.png")
        self.assertEqual(overlay.shape, (480, 864, 3))
        self.assertGreater(int(overlay[120, 220, 1]), int(overlay[0, 0, 1]))

        # Verify launcher forwards propainter + colmap flags
        run_args = launcher.parse_args([
            "--video", str(self.root / "C1094.MP4"),
            "--results-root", str(self.root / "results_gavs"),
            "--fps", "59.94",
            "--mask-method", "gsam2",
            "--mask-prompt", "water.",
            "--inpaint-method", "propainter",
            "--propainter-root", str(fake_pp),
            "--view-graph-calibrator",
        ])
        preprocess_cmd, _, _ = launcher.build_commands(run_args)
        self.assertIn("--inpaint-method", preprocess_cmd)
        self.assertEqual(preprocess_cmd[preprocess_cmd.index("--inpaint-method") + 1], "propainter")
        self.assertIn("--propainter-root", preprocess_cmd)
        self.assertIn("--view-graph-calibrator", preprocess_cmd)

    def test_smooth_unwrap_pose_jumps_handles_two_cluster_rigid_offset(self):
        import ast
        import math

        src = (pipeline.ROOT / "datasets" / "smooth.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        ns = {"np": np}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in ("_invert_se3", "_project_se3", "unwrap_pose_jumps"):
                exec(compile(ast.Module(body=[node], type_ignores=[]), "datasets/smooth.py", "exec"), ns)

        unwrap = ns["unwrap_pose_jumps"]
        L = 240
        true_poses = np.zeros((L, 4, 4), dtype=np.float64)
        for t in range(L):
            yaw = 0.01 * math.sin(t / 15.0)
            c, s = math.cos(yaw), math.sin(yaw)
            T = np.eye(4)
            T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
            T[:3, 3] = [0.002 * t, 0.005 * math.sin(t / 5.0), 0.001 * t]
            true_poses[t] = T

        theta = math.radians(109.72)
        M = np.eye(4)
        M[:3, :3] = [[1, 0, 0], [0, math.cos(theta), -math.sin(theta)], [0, math.sin(theta), math.cos(theta)]]
        M[:3, 3] = [1.5, -6.5, 7.4]
        cluster_b = {79, 80, 82, 83, 84, 85, 86, 88, 89, 90, 91} | set(range(93, L))
        corrupted = true_poses.copy()
        for t in cluster_b:
            corrupted[t] = M @ true_poses[t]

        with contextlib.redirect_stdout(io.StringIO()):
            cont, align = unwrap(corrupted)
        for t in range(L):
            np.testing.assert_allclose(align[t] @ cont[t], corrupted[t], atol=1e-6)
        dp = np.linalg.norm(np.diff(cont[:, :3, 3], axis=0), axis=1)
        cos_a = np.clip((np.einsum("nij,nij->n", cont[:-1, :3, :3], cont[1:, :3, :3]) - 1.0) * 0.5, -1.0, 1.0)
        dang = np.degrees(np.arccos(cos_a))
        self.assertLess(float(dp.max()), 0.01)
        self.assertLess(float(dang.max()), 0.5)

        cont_clean, align_clean = unwrap(true_poses)
        np.testing.assert_allclose(cont_clean, true_poses, atol=1e-12)
        np.testing.assert_allclose(align_clean, np.broadcast_to(np.eye(4), (L, 4, 4)), atol=1e-12)

    def test_motion_masks_and_telea_preserve_center_and_binary_masks(self):
        args = self.args("--mask-dilate", "0", "--inpaint-method", "telea")
        rng = np.random.default_rng(21)
        base = rng.integers(0, 256, (480, 864, 3), dtype=np.uint8)
        for i in range(5):
            rgb = base.copy()
            rgb[100:160, 150+i*45:210+i*45] = 255
            pipeline.save_array(args.frames_dir / f"{i:05d}.png", rgb, False)
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.generate_dynamic_masks(args)
        for path in pipeline.frames(args.masks_dir):
            mask = pipeline.read_mask(path, (864, 480))
            self.assertGreater(np.count_nonzero(mask), 100)
            self.assertLess(np.count_nonzero(mask), mask.size // 5)
        # Completion functions can be exercised independently of reconstruction.
        pipeline.save_array(args.scene_images / "00000.png", base, False)
        pipeline.save_array(args.scene_masks / "00000.png", np.zeros((480, 864), np.uint8), False)
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.generate_inpainted_images(args)
        pipeline.generate_inpainted_masks(args)
        completed = pipeline.read_rgb(args.inpainted_images_dir / "00000.png")
        self.assertEqual(completed.shape, (672, 1056, 3))
        np.testing.assert_array_equal(completed[96:576, 96:960], base)

    @unittest.skipUnless(os.getenv("GAVS_TEST_COLMAP"), "Set GAVS_TEST_COLMAP for executable check")
    def test_real_colmap_uses_appended_png_mask_name(self):
        args = self.args("--colmap", os.environ["GAVS_TEST_COLMAP"])
        rng = np.random.default_rng(4)
        rgb = rng.integers(0, 256, (480, 864, 3), dtype=np.uint8)
        images, masks = self.root / "images", self.root / "masks"
        for name in ("00000.png", "00001.png"):
            pipeline.save_array(images / name, rgb, False)
        pipeline.save_array(masks / "00000.png.png", np.zeros((480, 864), np.uint8), False)
        pipeline.save_array(masks / "00001.png.png", np.full((480, 864), 255, np.uint8), False)
        gpu_option = pipeline.colmap_options(args, "feature_extractor", "SiftExtraction.use_gpu", "FeatureExtraction.use_gpu")
        thread_option = pipeline.colmap_options(args, "feature_extractor", "SiftExtraction.num_threads", "FeatureExtraction.num_threads")
        result = subprocess.run([args.colmap, "feature_extractor", "--database_path", str(self.root / "test.db"),
            "--image_path", str(images), "--ImageReader.mask_path", str(masks),
            "--"+gpu_option, "0", "--"+thread_option, "1"], capture_output=True, text=True, errors="replace")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with contextlib.closing(sqlite3.connect(self.root / "test.db")) as database:
            counts = dict(database.execute("SELECT images.name, keypoints.rows FROM images JOIN keypoints USING(image_id)"))
        self.assertEqual(counts["00000.png"], 0)
        self.assertGreater(counts["00001.png"], 50)

    @unittest.skipUnless(os.getenv("GAVS_TEST_FFMPEG"), "Set GAVS_TEST_FFMPEG for executable check")
    def test_real_ffmpeg_extracts_64_correctly_named_and_sized_frames(self):
        ffmpeg = os.environ["GAVS_TEST_FFMPEG"]
        video = self.root / "input.mp4"
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc=size=960x540:rate=24", "-frames:v", "64", str(video)], check=True)
        args = self.args("--ffmpeg", ffmpeg, "--video", str(video))
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.extract_frames(args)
        files = pipeline.frames(args.frames_dir)
        self.assertEqual(len(files), 64)
        for file in files:
            with Image.open(file) as image:
                self.assertEqual(image.size, (864, 480))


if __name__ == "__main__":
    unittest.main()
