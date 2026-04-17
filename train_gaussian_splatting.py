"""
Train Gaussian Splatting on converted vKITTI2 data using minGS.
Supports lazy image loading to avoid OOM with large datasets.
"""

import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "minGS"))

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from gs.core.GaussianModel import GaussianModel
from gs.helpers.image import pil_to_torch
from gs.helpers.loss import mix_l1_ssim_loss
from gs.helpers.scene import estimate_scene_scale
from gs.helpers.transforms import qvec_to_rotmat
from gs.io.colmap import load_sparse_points
from gs.io.colmap.COLMAPCamera import COLMAPCamera
from gs.io.colmap.camera_parsing import get_fov, read_extrinsics_text, read_intrinsics_text
from gs.trainers.basic.helpers import densify, get_expon_lr_func, prune, prune_opacity_only, reset_opacities
from gs.visualization.TrainingViewer import TrainingViewer


class LazyCameraDataset:
    """Parses COLMAP metadata but only loads images on demand."""

    def __init__(self, colmap_path: str):
        cameras_extrinsic_file = os.path.join(colmap_path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(colmap_path, "sparse/0", "cameras.txt")
        camera_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        camera_intrinsics = read_intrinsics_text(cameras_intrinsic_file)
        self.images_folder = os.path.join(colmap_path, "images")

        self.entries = []
        for idx, key in enumerate(camera_extrinsics):
            extr = camera_extrinsics[key]
            intr = camera_intrinsics[extr.camera_id]
            R = np.transpose(qvec_to_rotmat(extr.qvec))
            t = np.array(extr.tvec)
            fov_x, fov_y = get_fov(intr)
            image_path = os.path.join(self.images_folder, os.path.basename(extr.name))
            point_indexes = np.where(extr.point3D_ids != -1)[0]
            self.entries.append({
                "R": R, "t": t, "fov_x": fov_x, "fov_y": fov_y,
                "image_path": image_path, "idx": idx,
                "point_indexes": point_indexes,
            })

    def __len__(self):
        return len(self.entries)

    def load_batch(self, indices: list) -> list:
        """Load a batch of cameras with images into memory."""
        cameras = []
        for i in indices:
            e = self.entries[i]
            pil_image = Image.open(e["image_path"])
            image = pil_to_torch(pil_image)
            cam = COLMAPCamera(
                pil_image.height, pil_image.width,
                e["fov_x"], e["fov_y"], e["R"], e["t"],
                image, e["image_path"], e["idx"], e["point_indexes"],
            )
            cameras.append(cam)
        return cameras

    def load_single(self, idx: int) -> COLMAPCamera:
        return self.load_batch([idx])[0]


def train_batched(
    model: GaussianModel,
    dataset: LazyCameraDataset,
    iterations: int = 7000,
    batch_size: int = 200,
    positions_lr_init: float = 0.00016,
    positions_lr_final: float = 0.0000016,
    position_lr_delay_mult: float = 0.01,
    position_lr_max_steps: int = 30000,
    rotations_lr: float = 0.001,
    scales_lr: float = 0.005,
    opacities_lr: float = 0.05,
    sh_coefficients_lr: float = 0.0025,
    device: str = "cuda",
    scene_scale: float = None,
    up_sh_interval: int = 1000,
    densify_interval: int = 100,
    densify_from_iter: int = 500,
    densify_until_iter: int = 5000,
    densify_grad_threshold: float = 0.0002,
    opacity_reset_interval: int = 3000,
    opacity_threshold: float = 0.005,
    screen_size_threshold: float = 20,
    world_size_threshold_multiplier: float = 0.1,
    reset_to_opacity: float = 0.01,
):
    model.to(device)
    viewer = TrainingViewer(model)

    if scene_scale is None:
        sample_indices = random.sample(range(len(dataset)), min(50, len(dataset)))
        sample_cams = dataset.load_batch(sample_indices)
        scene_scale = estimate_scene_scale(sample_cams).item()
        del sample_cams

    lr_groups = [
        {"params": [model.positions], "lr": positions_lr_init * scene_scale, "name": "positions"},
        {"params": [model.rotations], "lr": rotations_lr, "name": "rotations"},
        {"params": [model.scales], "lr": scales_lr, "name": "scales"},
        {"params": [model.opacities], "lr": opacities_lr, "name": "opacities"},
        {"params": [model.sh_coefficients_0], "lr": sh_coefficients_lr, "name": "sh_coefficients_0"},
        {"params": [model.sh_coefficients_rest], "lr": sh_coefficients_lr / 20.0, "name": "sh_coefficients_rest"},
    ]
    optimizer = torch.optim.Adam(lr_groups, lr=0.0, eps=1e-15)
    position_lr_scheduler = get_expon_lr_func(
        lr_init=positions_lr_init * scene_scale,
        lr_final=positions_lr_final * scene_scale,
        lr_delay_mult=position_lr_delay_mult,
        max_steps=position_lr_max_steps,
    )

    all_indices = list(range(len(dataset)))
    active_cameras = []
    active_sh_degree = 0
    batch_cursor = 0

    pbar = tqdm(range(iterations))
    for i in pbar:

        if (i % up_sh_interval == 0) and (active_sh_degree < model.sh_degree) and (i > 0):
            active_sh_degree += 1

        if len(active_cameras) == 0:
            if batch_cursor == 0:
                random.shuffle(all_indices)
            end = min(batch_cursor + batch_size, len(all_indices))
            batch_indices = all_indices[batch_cursor:end]
            active_cameras = dataset.load_batch(batch_indices)
            random.shuffle(active_cameras)
            batch_cursor = end if end < len(all_indices) else 0
            tqdm.write(f"  Loaded batch of {len(active_cameras)} cameras (total {len(dataset)})")

        for group in optimizer.param_groups:
            if "positions" in group["name"]:
                group["lr"] = position_lr_scheduler(i + 1)
                break

        camera = active_cameras.pop().to(device)
        rendered = model.forward(camera, active_sh_degree=active_sh_degree)
        loss = mix_l1_ssim_loss(rendered, camera.image)

        loss.backward()
        model.backprop_stats()

        with torch.no_grad():
            if densify_from_iter < i < densify_until_iter:
                if i % densify_interval == 0:
                    densify(model, optimizer, scene_scale, densify_grad_threshold)
                    if i > opacity_reset_interval:
                        prune(model, optimizer, scene_scale, opacity_threshold, screen_size_threshold, world_size_threshold_multiplier)
                    else:
                        prune_opacity_only(model, optimizer, opacity_threshold)

            if (i % opacity_reset_interval == 0) and (i > densify_from_iter):
                reset_opacities(model, optimizer, reset_to_opacity)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            viewer.render_once()
            pbar.set_description(f"Loss: {loss.item():.6f}")
            torch.cuda.empty_cache()

    viewer.finish_training_keep_alive()


def main():
    parser = argparse.ArgumentParser(description="Train 3D Gaussian Splatting on vKITTI2")
    parser.add_argument("--colmap_dir", type=str, default="colmap")
    parser.add_argument("--output_dir", type=str, default="checkpoint")
    parser.add_argument("--iterations", type=int, default=7_000)
    parser.add_argument("--batch_size", type=int, default=200,
                        help="Number of cameras loaded in memory at once")
    parser.add_argument("--sh_degree", type=int, default=3)
    parser.add_argument("--densify_until_iter", type=int, default=5_000)
    parser.add_argument("--densify_from_iter", type=int, default=500)
    parser.add_argument("--densify_interval", type=int, default=100)
    parser.add_argument("--opacity_reset_interval", type=int, default=3_000)
    parser.add_argument("--position_lr_init", type=float, default=0.00016)
    parser.add_argument("--position_lr_final", type=float, default=0.0000016)
    parser.add_argument("--scales_lr", type=float, default=0.005)
    parser.add_argument("--constant_scale", type=float, default=0.1)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Training 3D Gaussian Splatting on vKITTI2 (minGS)")
    print("=" * 60)
    print(f"  Source data:  {args.colmap_dir}")
    print(f"  Output model: {args.output_dir}")
    print(f"  Iterations:   {args.iterations}")
    print(f"  Batch size:   {args.batch_size}")
    print("=" * 60)

    print("\nParsing camera metadata (lazy, no images loaded yet)...")
    dataset = LazyCameraDataset(args.colmap_dir)
    print(f"  Found {len(dataset)} cameras")

    print("Loading point cloud...")
    pointcloud = load_sparse_points(args.colmap_dir)
    print(f"  {pointcloud.points.shape[0]} points")

    print("\nInitializing Gaussian model...")
    model = GaussianModel.from_point_cloud(
        pointcloud, constant_scale=args.constant_scale
    ).cuda()
    print(f"  Initial Gaussians: {model.positions.shape[0]}")

    print("\nStarting training...")
    train_batched(
        model, dataset,
        iterations=args.iterations,
        batch_size=args.batch_size,
        positions_lr_init=args.position_lr_init,
        positions_lr_final=args.position_lr_final,
        scales_lr=args.scales_lr,
        densify_interval=args.densify_interval,
        densify_from_iter=args.densify_from_iter,
        densify_until_iter=args.densify_until_iter,
        opacity_reset_interval=args.opacity_reset_interval,
    )

    ply_path = output_dir / "point_cloud.ply"
    model.save_ply(str(ply_path))
    print(f"\nModel saved to: {ply_path}")
    print(f"Final Gaussians: {model.positions.shape[0]}")


if __name__ == "__main__":
    main()
