"""
Download Virtual KITTI 2 dataset.

Downloads RGB, depth, and text ground truth for the specified scene.
Files are downloaded from the official vKITTI2 mirrors.
"""

import argparse
import os
import subprocess
import tarfile
from pathlib import Path


VKITTI2_BASE_URL = "https://download.europe.naverlabs.com/virtual_kitti_2.0.3"
COMPONENTS = {
    "rgb": "vkitti_2.0.3_rgb.tar",
    "depth": "vkitti_2.0.3_depth.tar",
    "textgt": "vkitti_2.0.3_textgt.tar.gz",
}


def download_file(url: str, dest: Path):
    """Download a file using wget with resume support."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["wget", "-c", "--progress=bar:force", "-O", str(dest), url]
    print(f"Downloading: {url}")
    print(f"       -> {dest}")
    subprocess.run(cmd, check=True)


def extract_tar(tar_path: Path, extract_to: Path):
    """Extract tar archive."""
    print(f"Extracting: {tar_path} -> {extract_to}")
    extract_to.mkdir(parents=True, exist_ok=True)
    with tarfile.open(str(tar_path), "r") as tar:
        tar.extractall(path=str(extract_to))
    print(f"  Done extracting {tar_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Download vKITTI2 dataset")
    parser.add_argument("--output_dir", type=str, default="/workspace/vkitti2/data/vkitti2",
                        help="Output directory")
    parser.add_argument("--components", nargs="+", default=["depth", "textgt"],
                        choices=["rgb", "depth", "textgt"],
                        help="Which components to download")
    parser.add_argument("--keep_tar", action="store_true",
                        help="Keep tar files after extraction")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tar_dir = output_dir / "_downloads"
    tar_dir.mkdir(exist_ok=True)

    for comp in args.components:
        filename = COMPONENTS[comp]
        tar_path = tar_dir / filename
        url = f"{VKITTI2_BASE_URL}/{filename}"

        if not tar_path.exists():
            download_file(url, tar_path)
        else:
            print(f"Already downloaded: {tar_path}")

        expected_dir = output_dir / filename.replace(".tar", "")
        if not expected_dir.exists():
            extract_tar(tar_path, output_dir)
        else:
            print(f"Already extracted: {expected_dir}")

        if not args.keep_tar and tar_path.exists():
            print(f"Removing tar: {tar_path}")
            tar_path.unlink()

    if tar_dir.exists() and not any(tar_dir.iterdir()):
        tar_dir.rmdir()

    print(f"\nvKITTI2 dataset ready at: {output_dir}")
    print("Contents:")
    for p in sorted(output_dir.iterdir()):
        if not p.name.startswith("_"):
            print(f"  {p.name}/")


if __name__ == "__main__":
    main()
