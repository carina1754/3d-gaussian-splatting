"""
Download Virtual KITTI 2 dataset.

Downloads RGB, depth, and text ground truth for the specified scene.
Files are downloaded from the official vKITTI2 mirrors.
"""

import argparse
import os
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


VKITTI2_BASE_URL = "https://download.europe.naverlabs.com/virtual_kitti_2.0.3"
COMPONENTS = {
    "rgb": "vkitti_2.0.3_rgb.tar",
    "depth": "vkitti_2.0.3_depth.tar",
    "textgt": "vkitti_2.0.3_textgt.tar.gz",
}


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["wget", "-c", "--progress=bar:force", "-O", str(dest), url]
    print(f"[download] {url}")
    subprocess.run(cmd, check=True)


def extract_tar(tar_path: Path, extract_to: Path):
    print(f"[extract ] {tar_path.name} -> {extract_to}")
    extract_to.mkdir(parents=True, exist_ok=True)
    with tarfile.open(str(tar_path), "r") as tar:
        tar.extractall(path=str(extract_to))
    print(f"[done    ] {tar_path.name}")


def process_component(comp: str, tar_dir: Path, output_dir: Path, keep_tar: bool):
    filename = COMPONENTS[comp]
    tar_path = tar_dir / filename
    url = f"{VKITTI2_BASE_URL}/{filename}"

    if not tar_path.exists():
        download_file(url, tar_path)
    else:
        print(f"[skip    ] already downloaded: {tar_path.name}")

    expected_dir = output_dir / filename.replace(".tar.gz", "").replace(".tar", "")
    if not expected_dir.exists():
        extract_tar(tar_path, output_dir)
    else:
        print(f"[skip    ] already extracted: {expected_dir.name}")

    if not keep_tar and tar_path.exists():
        print(f"[remove  ] {tar_path.name}")
        tar_path.unlink()


def main():
    parser = argparse.ArgumentParser(description="Download vKITTI2 dataset")
    parser.add_argument("--output_dir", type=str, default="data/vkitti2",
                        help="Output directory")
    parser.add_argument("--components", nargs="+", default=["rgb", "depth", "textgt"],
                        choices=["rgb", "depth", "textgt"],
                        help="Which components to download")
    parser.add_argument("--keep_tar", action="store_true",
                        help="Keep tar files after extraction")
    parser.add_argument("--workers", type=int, default=3,
                        help="Number of parallel download workers (default: 3)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tar_dir = output_dir / "_downloads"
    tar_dir.mkdir(exist_ok=True)

    workers = min(args.workers, len(args.components))
    print(f"Downloading {len(args.components)} component(s) with {workers} worker(s)...\n")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_component, comp, tar_dir, output_dir, args.keep_tar): comp
            for comp in args.components
        }
        for future in as_completed(futures):
            comp = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"[ERROR   ] {comp}: {e}")
                raise

    if tar_dir.exists() and not any(tar_dir.iterdir()):
        tar_dir.rmdir()

    print(f"\nvKITTI2 dataset ready at: {output_dir}")
    print("Contents:")
    for p in sorted(output_dir.iterdir()):
        if not p.name.startswith("_"):
            print(f"  {p.name}/")


if __name__ == "__main__":
    main()
