"""
Full pipeline: vKITTI2 -> COLMAP format -> Gaussian Splatting (minGS) -> Render.

Usage:
    python run_pipeline.py                                    # Full pipeline
    python run_pipeline.py --skip_download                    # Data already downloaded
    python run_pipeline.py --only_convert                     # Only convert, no training
    python run_pipeline.py --skip_download --skip_convert     # Only train + render
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list, desc: str):
    print(f"\n{'=' * 60}")
    print(f"  STEP: {desc}")
    print(f"{'=' * 60}")
    print(f"  CMD: {' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\nERROR: {desc} failed with return code {result.returncode}")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="vKITTI2 + 3D Gaussian Splatting Pipeline")
    parser.add_argument("--vkitti2_root", type=str, default="./data/vkitti2")
    parser.add_argument("--scene", type=str, default="Scene01",
                        choices=["Scene01", "Scene02", "Scene06", "Scene18", "Scene20"])
    parser.add_argument("--variation", type=str, default="clone")
    parser.add_argument("--camera_id", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--iterations", type=int, default=7_000)
    parser.add_argument("--frame_step", type=int, default=1)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max_points", type=int, default=300_000)

    parser.add_argument("--skip_download", action="store_true")
    parser.add_argument("--skip_convert", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_render", action="store_true")
    parser.add_argument("--only_convert", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).parent
    output_dir = Path(args.output_dir)
    tag = f"{args.scene}_{args.variation}_cam{args.camera_id}"
    colmap_dir = output_dir / tag / "colmap"
    model_dir = output_dir / tag / "model"
    render_dir = output_dir / tag / "renders"

    # Step 1: Download
    if not args.skip_download:
        run([
            sys.executable, str(project_root / "download_vkitti2.py"),
            "--output_dir", str(args.vkitti2_root),
            "--components", "rgb", "depth", "textgt",
        ], "Download vKITTI2 dataset")

    # Step 2: Convert to COLMAP format
    if not args.skip_convert:
        run([
            sys.executable, str(project_root / "convert_vkitti2_to_colmap.py"),
            "--vkitti2_root", str(args.vkitti2_root),
            "--scene", args.scene,
            "--variation", args.variation,
            "--camera_id", str(args.camera_id),
            "--output_dir", str(colmap_dir),
            "--stride", str(args.stride),
            "--max_points", str(args.max_points),
            "--frame_step", str(args.frame_step),
        ], "Convert vKITTI2 to COLMAP format")

    if args.only_convert:
        print("\n--only_convert specified, stopping after conversion.")
        return

    # Step 3: Train Gaussian Splatting (minGS)
    if not args.skip_train:
        run([
            sys.executable, str(project_root / "train_gaussian_splatting.py"),
            "--colmap_dir", str(colmap_dir),
            "--output_dir", str(model_dir),
            "--iterations", str(args.iterations),
        ], "Train 3D Gaussian Splatting (minGS)")

    # Step 4: Render
    if not args.skip_render:
        run([
            sys.executable, str(project_root / "render_results.py"),
            "--model_path", str(model_dir / "point_cloud.ply"),
            "--colmap_dir", str(colmap_dir),
            "--output_dir", str(render_dir),
        ], "Render trained model")

    # Step 5: Export viewable point cloud
    run([
        sys.executable, str(project_root / "visualize_pointcloud.py"),
        "--ply_path", str(model_dir / "point_cloud.ply"),
        "--output", str(model_dir / "point_cloud_vis.ply"),
    ], "Export point cloud visualization")

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  COLMAP data:    {colmap_dir}")
    print(f"  Trained model:  {model_dir / 'point_cloud.ply'}")
    print(f"  Renders:        {render_dir}")
    print(f"  Viewable cloud: {model_dir / 'point_cloud_vis.ply'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
