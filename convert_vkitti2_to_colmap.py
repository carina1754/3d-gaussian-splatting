"""
Convert Virtual KITTI 2 dataset to COLMAP text format for Gaussian Splatting.

vKITTI2 directory structure expected:
  vkitti2/
    vkitti_2.0.3_rgb/Scene01/clone/frames/rgb/Camera_0/rgb_00000.jpg
    vkitti_2.0.3_depth/Scene01/clone/frames/depth/Camera_0/depth_00000.png
    vkitti_2.0.3_textgt/Scene01/clone/extrinsic.txt
    vkitti_2.0.3_textgt/Scene01/clone/intrinsic.txt

Output COLMAP text format:
  colmap_input/
    images/            <- symlinked rgb images
    sparse/0/
      cameras.txt      <- PINHOLE camera intrinsics
      images.txt       <- per-image extrinsics (quaternion + translation)
      points3D.txt     <- initial 3D points from depth back-projection
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def parse_intrinsics(path: Path, camera_id: int) -> dict:
    """Parse vKITTI2 intrinsic.txt -> {frame: 3x3 K matrix}.

    Format: frame cameraID K[0,0] K[1,1] K[0,2] K[1,2]  (fx fy cx cy)
    """
    intrinsics = {}
    with open(path) as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split()
            frame = int(parts[0])
            cam = int(parts[1])
            if cam != camera_id:
                continue
            fx, fy, cx, cy = [float(x) for x in parts[2:6]]
            K = np.array([
                [fx, 0, cx],
                [0, fy, cy],
                [0,  0,  1],
            ])
            intrinsics[frame] = K
    return intrinsics


def parse_extrinsics(path: Path, camera_id: int) -> dict:
    """Parse vKITTI2 extrinsic.txt -> {frame: 4x4 matrix}.

    Format: frame cameraID r1,1 r1,2 ... t3 0 0 0 1  (16 values = 4x4 row-major)
    """
    extrinsics = {}
    with open(path) as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split()
            frame = int(parts[0])
            cam = int(parts[1])
            if cam != camera_id:
                continue
            vals = [float(x) for x in parts[2:]]
            E = np.array(vals).reshape(4, 4)
            extrinsics[frame] = E
    return extrinsics


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to quaternion (w, x, y, z)."""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]
    ]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def back_project_depth_with_color(depth_path: Path, rgb_path: Path,
                                   K: np.ndarray, w2c: np.ndarray,
                                   stride: int = 4, max_depth: float = 500.0) -> tuple:
    """Back-project depth map to world-space 3D points, sampling color from RGB."""
    depth_img = cv2.imread(str(depth_path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    rgb_img = cv2.imread(str(rgb_path))
    if depth_img is None or rgb_img is None:
        return np.empty((0, 3)), np.empty((0, 3))

    if len(depth_img.shape) == 3:
        depth = depth_img[:, :, 0].astype(np.float32)
    else:
        depth = depth_img.astype(np.float32)

    depth = depth / 100.0
    rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

    h, w = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    v_coords, u_coords = np.mgrid[0:h:stride, 0:w:stride]
    v_coords = v_coords.flatten()
    u_coords = u_coords.flatten()
    z = depth[v_coords, u_coords]

    valid = (z > 0.1) & (z < max_depth)
    u_coords = u_coords[valid]
    v_coords = v_coords[valid]
    z = z[valid]

    colors = rgb_img[v_coords, u_coords]

    x = (u_coords - cx) * z / fx
    y = (v_coords - cy) * z / fy

    pts_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)

    c2w = np.linalg.inv(w2c)
    pts_world = (c2w @ pts_cam.T).T[:, :3]

    return pts_world, colors


def write_cameras_txt(path: Path, K: np.ndarray, width: int, height: int):
    """Write COLMAP cameras.txt with a single PINHOLE camera."""
    with open(path, "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: 1\n")
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        f.write(f"1 PINHOLE {width} {height} {fx} {fy} {cx} {cy}\n")


def write_images_txt(path: Path, image_entries: list):
    """Write COLMAP images.txt with extrinsics for each frame.

    image_entries: list of (image_name, extrinsic_4x4) tuples.
    """
    with open(path, "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(image_entries)}\n")
        for idx, (image_name, w2c) in enumerate(image_entries):
            R = w2c[:3, :3]
            t = w2c[:3, 3]
            qvec = rotmat2qvec(R)
            image_id = idx + 1
            f.write(f"{image_id} {qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} "
                    f"{t[0]} {t[1]} {t[2]} 1 {image_name}\n")
            f.write("\n")


def write_points3D_txt(path: Path, points: np.ndarray, colors: np.ndarray):
    """Write COLMAP points3D.txt."""
    with open(path, "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        f.write(f"# Number of points: {len(points)}\n")
        for i in range(len(points)):
            x, y, z = points[i]
            r, g, b = int(colors[i, 0]), int(colors[i, 1]), int(colors[i, 2])
            f.write(f"{i + 1} {x} {y} {z} {r} {g} {b} 0.0\n")


ALL_SCENES = ["Scene01", "Scene02", "Scene06", "Scene18", "Scene20"]
ALL_VARIATIONS = ["clone", "fog", "morning", "overcast", "rain", "sunset",
                  "15-deg-left", "15-deg-right", "30-deg-left", "30-deg-right"]
ANGLE_VARIATIONS = ["clone", "15-deg-left", "15-deg-right", "30-deg-left", "30-deg-right"]


def _load_scene(vkitti2_root: Path, scene: str, variation: str, camera_id: int,
                frame_step: int = 1):
    """Load intrinsics, extrinsics, and paths for a single scene+variation."""
    textgt_dir = vkitti2_root / scene / variation
    rgb_dir = vkitti2_root / scene / variation / "frames" / "rgb" / f"Camera_{camera_id}"
    depth_dir = vkitti2_root / scene / variation / "frames" / "depth" / f"Camera_{camera_id}"

    for d in [textgt_dir, rgb_dir]:
        if not d.exists():
            raise FileNotFoundError(f"Directory not found: {d}")

    intrinsics = parse_intrinsics(textgt_dir / "intrinsic.txt", camera_id)
    extrinsics = parse_extrinsics(textgt_dir / "extrinsic.txt", camera_id)

    frames = sorted(set(intrinsics.keys()) & set(extrinsics.keys()))
    frames = frames[::frame_step]

    return intrinsics, extrinsics, frames, rgb_dir, depth_dir


def convert(vkitti2_root: Path, scenes: list, variations: list, camera_ids: list,
            output_dir: Path, stride: int = 4, max_points: int = 300_000,
            frame_step: int = 1):
    """Convert one or more vKITTI2 scenes/variations/cameras into a single COLMAP dataset."""

    images_dir = output_dir / "images"
    sparse_dir = output_dir / "sparse" / "0"
    images_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    multi_scene = len(scenes) > 1
    multi_var = len(variations) > 1
    multi_cam = len(camera_ids) > 1

    image_entries = []
    all_points = []
    all_colors = []
    K_ref = None
    width, height = None, None

    for scene in scenes:
      for variation in variations:
        for cam_id in camera_ids:
            tag = ""
            if multi_scene:
                tag += f"{scene}_"
            if multi_var:
                tag += f"{variation}_"
            if multi_cam:
                tag += f"cam{cam_id}_"

            print(f"\n--- {scene} / {variation} / Camera_{cam_id} ---")
            intrinsics, extrinsics, frames, rgb_dir, depth_dir = _load_scene(
                vkitti2_root, scene, variation, cam_id, frame_step)
            print(f"  {len(frames)} frames")

            for frame in tqdm(frames, desc=f"  Copy images"):
                src = rgb_dir / f"rgb_{frame:05d}.jpg"
                if not src.exists():
                    src = rgb_dir / f"rgb_{frame:05d}.png"
                ext = src.suffix
                dst_name = f"{tag}rgb_{frame:05d}{ext}"
                dst = images_dir / dst_name
                if src.exists() and not dst.exists():
                    shutil.copy2(str(src), str(dst))
                image_entries.append((dst_name, extrinsics[frame]))

            first_K = intrinsics[frames[0]]
            if K_ref is None:
                K_ref = first_K
                first_img = cv2.imread(str(next(images_dir.iterdir())))
                height, width = first_img.shape[:2]

            sample_frames = frames[::max(1, len(frames) // 50)]
            has_depth = depth_dir.exists()
            if has_depth:
                for frame in tqdm(sample_frames, desc=f"  Depth backproj"):
                    depth_path = depth_dir / f"depth_{frame:05d}.png"
                    rgb_path = rgb_dir / f"rgb_{frame:05d}.jpg"
                    if not rgb_path.exists():
                        rgb_path = rgb_dir / f"rgb_{frame:05d}.png"
                    if depth_path.exists() and rgb_path.exists():
                        pts, cols = back_project_depth_with_color(
                            depth_path, rgb_path, intrinsics[frame], extrinsics[frame],
                            stride=stride)
                        all_points.append(pts)
                        all_colors.append(cols)

    print(f"\nImage size: {width}x{height}")
    print(f"Intrinsics: fx={K_ref[0,0]:.1f}, fy={K_ref[1,1]:.1f}, cx={K_ref[0,2]:.1f}, cy={K_ref[1,2]:.1f}")
    print(f"Total images: {len(image_entries)} ({len(scenes)} scenes x {len(variations)} variations x {len(camera_ids)} cameras)")

    write_cameras_txt(sparse_dir / "cameras.txt", K_ref, width, height)
    write_images_txt(sparse_dir / "images.txt", image_entries)

    if all_points:
        points = np.concatenate(all_points, axis=0)
        colors = np.concatenate(all_colors, axis=0)
        if len(points) > max_points:
            indices = np.random.choice(len(points), max_points, replace=False)
            points = points[indices]
            colors = colors[indices]
        print(f"Writing {len(points)} initial 3D points")
        write_points3D_txt(sparse_dir / "points3D.txt", points, colors)
    else:
        write_points3D_txt(sparse_dir / "points3D.txt", np.empty((0, 3)), np.empty((0, 3)))

    print(f"\nConversion complete! Output: {output_dir}")
    print(f"  cameras.txt:  {sparse_dir / 'cameras.txt'}")
    print(f"  images.txt:   {sparse_dir / 'images.txt'}")
    print(f"  points3D.txt: {sparse_dir / 'points3D.txt'}")
    print(f"  images:       {images_dir} ({len(list(images_dir.iterdir()))} files)")


def main():
    parser = argparse.ArgumentParser(description="Convert vKITTI2 to COLMAP format")
    parser.add_argument("--vkitti2_root", type=str, required=True,
                        help="Root directory of vKITTI2 dataset")
    parser.add_argument("--scene", type=str, default="Scene20",
                        help="Scene name (Scene01, Scene02, ...) or 'all' for every scene")
    parser.add_argument("--variation", type=str, default="angles",
                        help="'angles' (clone+deg variants), 'all' (every variation), or a specific name")
    parser.add_argument("--camera_id", type=str, default="both",
                        help="Camera ID: 0, 1, or 'both' for stereo pair")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for COLMAP format data")
    parser.add_argument("--stride", type=int, default=1,
                        help="Pixel stride for depth back-projection (higher=fewer points)")
    parser.add_argument("--max_points", type=int, default=1_000_000,
                        help="Maximum number of initial 3D points")
    parser.add_argument("--frame_step", type=int, default=1,
                        help="Use every N-th frame (1=all frames)")
    args = parser.parse_args()

    if args.scene.lower() == "all":
        scenes = ALL_SCENES
    else:
        scenes = [args.scene]

    if args.variation.lower() == "all":
        variations = ALL_VARIATIONS
    elif args.variation.lower() == "angles":
        variations = ANGLE_VARIATIONS
    else:
        variations = [args.variation]

    if args.camera_id.lower() == "both":
        camera_ids = [0, 1]
    else:
        camera_ids = [int(args.camera_id)]

    convert(
        vkitti2_root=Path(args.vkitti2_root),
        scenes=scenes,
        variations=variations,
        camera_ids=camera_ids,
        output_dir=Path(args.output_dir),
        stride=args.stride,
        max_points=args.max_points,
        frame_step=args.frame_step,
    )


if __name__ == "__main__":
    main()
