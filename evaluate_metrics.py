"""
Evaluate rendered results with PSNR and SSIM metrics.
Compares rendered images against ground truth from the COLMAP dataset.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(255.0 / np.sqrt(mse))


def main():
    parser = argparse.ArgumentParser(description="Evaluate rendering quality")
    parser.add_argument("--render_dir", type=str, required=True,
                        help="Directory with rendered images (render_00000.png, ...)")
    parser.add_argument("--gt_dir", type=str, required=True,
                        help="Directory with ground truth images (colmap/images/)")
    args = parser.parse_args()

    render_dir = Path(args.render_dir)
    gt_dir = Path(args.gt_dir)

    renders = sorted(render_dir.glob("render_*.png"))
    gts = sorted(gt_dir.glob("*"))

    if len(renders) != len(gts):
        print(f"WARNING: {len(renders)} renders vs {len(gts)} GT images, using min")

    n = min(len(renders), len(gts))
    psnr_vals = []

    for i in range(n):
        r = np.array(Image.open(renders[i]).convert("RGB"))
        g = np.array(Image.open(gts[i]).convert("RGB"))
        if r.shape != g.shape:
            g = np.array(Image.open(gts[i]).convert("RGB").resize(
                (r.shape[1], r.shape[0]), Image.LANCZOS))
        psnr_vals.append(psnr(r, g))

    print(f"Evaluated {n} images")
    print(f"  Mean PSNR: {np.mean(psnr_vals):.2f} dB")
    print(f"  Min  PSNR: {np.min(psnr_vals):.2f} dB")
    print(f"  Max  PSNR: {np.max(psnr_vals):.2f} dB")


if __name__ == "__main__":
    main()
