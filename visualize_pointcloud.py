"""
Visualize a trained Gaussian Splatting model as a simple colored point cloud.

Extracts Gaussian centers and colors from the trained .ply file
and exports to a standard PLY viewable in MeshLab, CloudCompare, etc.
"""

import argparse
import struct
from pathlib import Path

import numpy as np
from plyfile import PlyData


def load_gaussian_ply(ply_path: Path) -> tuple:
    plydata = PlyData.read(str(ply_path))
    vertices = plydata["vertex"]

    xyz = np.stack([
        np.array(vertices["x"]),
        np.array(vertices["y"]),
        np.array(vertices["z"]),
    ], axis=1)

    sh_dc_0 = np.array(vertices["f_dc_0"])
    sh_dc_1 = np.array(vertices["f_dc_1"])
    sh_dc_2 = np.array(vertices["f_dc_2"])

    C0 = 0.28209479177387814
    colors = np.clip(np.stack([
        sh_dc_0 * C0 + 0.5,
        sh_dc_1 * C0 + 0.5,
        sh_dc_2 * C0 + 0.5,
    ], axis=1), 0, 1)

    opacity = 1.0 / (1.0 + np.exp(-np.array(vertices["opacity"])))

    return xyz, colors, opacity


def export_simple_ply(xyz: np.ndarray, colors: np.ndarray, output_path: Path):
    colors_u8 = (colors * 255).astype(np.uint8)
    n = len(xyz)

    header = f"""ply
format binary_little_endian 1.0
element vertex {n}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""
    with open(output_path, "wb") as f:
        f.write(header.encode("ascii"))
        for i in range(n):
            f.write(struct.pack("<fff", xyz[i, 0], xyz[i, 1], xyz[i, 2]))
            f.write(struct.pack("<BBB", colors_u8[i, 0], colors_u8[i, 1], colors_u8[i, 2]))


def main():
    parser = argparse.ArgumentParser(description="Visualize Gaussian Splatting point cloud")
    parser.add_argument("--ply_path", type=str,default='checkpoint/point_cloud.ply', 
                        help="Path to trained point_cloud.ply")
    parser.add_argument("--output", type=str, default='output.ply',
                        help="Output PLY path (default: alongside input as _vis.ply)")
    parser.add_argument("--opacity_threshold", type=float, default=0.05)
    args = parser.parse_args()

    ply_path = Path(args.ply_path)
    if not ply_path.exists():
        print(f"ERROR: PLY not found at {ply_path}")
        return

    print(f"Loading: {ply_path}")
    xyz, colors, opacity = load_gaussian_ply(ply_path)
    print(f"Total Gaussians: {len(xyz)}")

    mask = opacity > args.opacity_threshold
    xyz, colors, opacity = xyz[mask], colors[mask], opacity[mask]
    print(f"After opacity filter (>{args.opacity_threshold}): {len(xyz)} points")

    output_path = Path(args.output) if args.output else ply_path.with_name("point_cloud_vis.ply")
    export_simple_ply(xyz, colors, output_path)
    print(f"Exported: {output_path}")

    print(f"\nBounds X: [{xyz[:, 0].min():.2f}, {xyz[:, 0].max():.2f}]")
    print(f"Bounds Y: [{xyz[:, 1].min():.2f}, {xyz[:, 1].max():.2f}]")
    print(f"Bounds Z: [{xyz[:, 2].min():.2f}, {xyz[:, 2].max():.2f}]")


if __name__ == "__main__":
    main()
