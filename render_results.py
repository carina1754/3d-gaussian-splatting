"""
Render results from a trained Gaussian Splatting model using minGS.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "minGS"))

import torch
from PIL import Image
from tqdm import tqdm
from gs.core.GaussianModel import GaussianModel
from gs.io.colmap import load


def main():
    parser = argparse.ArgumentParser(description="Render from trained 3DGS model")
    parser.add_argument("--model_path", type=str, default="checkpoint",
                        help="Path to trained point_cloud.ply")
    parser.add_argument("--colmap_dir", type=str, default="colmap",
                        help="Path to COLMAP dataset (for camera poses)")
    parser.add_argument("--output_dir", type=str, default="renders",
                        help="Path to save rendered images")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cameras...")
    cameras, _ = load(args.colmap_dir)
    print(f"  {len(cameras)} cameras loaded")

    print(f"Loading model from {args.model_path}...")
    ply_file = Path(args.model_path) / "point_cloud.ply" if Path(args.model_path).is_dir() else Path(args.model_path)
    model = GaussianModel.from_ply(str(ply_file)).cuda()
    print(f"  {model.positions.shape[0]} Gaussians")

    print(f"Rendering to {output_dir}/...")
    with torch.no_grad():
        for i, camera in enumerate(tqdm(cameras, desc="Rendering")):
            camera = camera.to("cuda")
            rendered = model.forward(camera)
            img = rendered.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            img = (img * 255).astype("uint8")
            Image.fromarray(img).save(output_dir / f"render_{i:05d}.png")

    print(f"Saved {len(cameras)} rendered images to {output_dir}/")


if __name__ == "__main__":
    main()
