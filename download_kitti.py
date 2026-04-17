"""
Download KITTI dataset.

Supports odometry, depth, and object detection splits.
Files are downloaded from the official KITTI S3 mirror.
"""

import argparse
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


KITTI_BASE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti"

COMPONENTS = {
    # Odometry
    "odometry_color":    ("data_odometry_color.zip",     "odometry"),
    "odometry_gray":     ("data_odometry_gray.zip",      "odometry"),
    "odometry_velodyne": ("data_odometry_velodyne.zip",  "odometry"),
    "odometry_poses":    ("data_odometry_poses.zip",     "odometry"),
    "odometry_calib":    ("data_odometry_calib.zip",     "odometry"),
    # Depth completion
    "depth_annotated":   ("data_depth_annotated.zip",    "depth"),
    "depth_velodyne":    ("data_depth_velodyne.zip",     "depth"),
    "depth_selection":   ("data_depth_selection.zip",    "depth"),
    # Object detection
    "object_image_2":    ("data_object_image_2.zip",     "object"),
    "object_image_3":    ("data_object_image_3.zip",     "object"),
    "object_velodyne":   ("data_object_velodyne.zip",    "object"),
    "object_calib":      ("data_object_calib.zip",       "object"),
    "object_label_2":    ("data_object_label_2.zip",     "object"),
}

PRESETS = {
    "odometry": ["odometry_color", "odometry_gray", "odometry_velodyne",
                 "odometry_poses", "odometry_calib"],
    "depth":    ["depth_annotated", "depth_velodyne", "depth_selection"],
    "object":   ["object_image_2", "object_image_3", "object_velodyne",
                 "object_calib", "object_label_2"],
}


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["wget", "-c", "--progress=bar:force", "-O", str(dest), url]
    print(f"[download] {url}")
    subprocess.run(cmd, check=True)


def extract_zip(zip_path: Path, extract_to: Path):
    print(f"[extract ] {zip_path.name} -> {extract_to}")
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        zf.extractall(path=str(extract_to))
    print(f"[done    ] {zip_path.name}")


def process_component(comp: str, zip_dir: Path, output_dir: Path, keep_zip: bool):
    filename, subdir = COMPONENTS[comp]
    zip_path = zip_dir / filename
    url = f"{KITTI_BASE_URL}/{filename}"
    dest_dir = output_dir / subdir

    if not zip_path.exists():
        download_file(url, zip_path)
    else:
        print(f"[skip    ] already downloaded: {zip_path.name}")

    marker = dest_dir / f".extracted_{comp}"
    if not marker.exists():
        extract_zip(zip_path, dest_dir)
        marker.touch()
    else:
        print(f"[skip    ] already extracted: {comp}")

    if not keep_zip and zip_path.exists():
        print(f"[remove  ] {zip_path.name}")
        zip_path.unlink()


def resolve_components(args_components: list[str], preset: str | None) -> list[str]:
    if preset:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(PRESETS)}")
        return PRESETS[preset]
    return args_components


def main():
    parser = argparse.ArgumentParser(description="Download KITTI dataset")
    parser.add_argument("--output_dir", type=str, default="data/kitti",
                        help="Output directory")
    parser.add_argument("--preset", type=str, choices=list(PRESETS),
                        help="Download a named component group (odometry|depth|object)")
    parser.add_argument("--components", nargs="+", choices=list(COMPONENTS),
                        default=["odometry_color", "odometry_poses", "odometry_calib"],
                        help="Individual components to download (ignored if --preset is set)")
    parser.add_argument("--keep_zip", action="store_true",
                        help="Keep zip files after extraction")
    parser.add_argument("--workers", type=int, default=3,
                        help="Number of parallel download workers (default: 3)")
    args = parser.parse_args()

    components = resolve_components(args.components, args.preset)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_dir = output_dir / "_downloads"
    zip_dir.mkdir(exist_ok=True)

    workers = min(args.workers, len(components))
    print(f"Downloading {len(components)} component(s) with {workers} worker(s)...\n")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_component, comp, zip_dir, output_dir, args.keep_zip): comp
            for comp in components
        }
        for future in as_completed(futures):
            comp = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"[ERROR   ] {comp}: {e}")
                raise

    if zip_dir.exists() and not any(zip_dir.iterdir()):
        zip_dir.rmdir()

    print(f"\nKITTI dataset ready at: {output_dir}")
    print("Contents:")
    for p in sorted(output_dir.iterdir()):
        if not p.name.startswith("_"):
            print(f"  {p.name}/")


if __name__ == "__main__":
    main()
