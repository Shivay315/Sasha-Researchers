#!/usr/bin/env python
"""Demo helper: score and visualise the restorations produced by inference.py.

    python demo/tools/compare.py

Reads `demo/input`, `demo/output` and `demo/ground_truth` (all relative to the
repository root) and prints a PSNR table comparing the restored images against
bicubic upsampling. If matplotlib is installed it also writes a side-by-side
comparison PNG to `demo/output/comparison.png`, which is the frame to show in
the hackathon video.

Only numpy is required. matplotlib is optional -- without it the table still
prints and only the PNG is skipped.

PSNR here is plain 10*log10(1/MSE) on the [0,1] range, the same definition used
for the reported validation metrics.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "demo" / "input"
OUT_DIR = ROOT / "demo" / "output"
GT_DIR = ROOT / "demo" / "ground_truth"


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def bicubic_x2(lr: np.ndarray) -> np.ndarray:
    """Bicubic 2x upsample, matching the baseline used in the reported numbers.

    Uses torch so the result is identical to the network's own internal
    bicubic skip connection (align_corners=False, Catmull-Rom a=-0.75).
    """
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(lr.astype(np.float32))[None, None]
    up = F.interpolate(t, scale_factor=2, mode="bicubic", align_corners=False)
    return up.clamp(0.0, 1.0)[0, 0].numpy()


def main() -> int:
    if not OUT_DIR.is_dir() or not sorted(OUT_DIR.glob("*.npy")):
        print("ERROR: no restored .npy files in demo/output.\n"
              "Run the inference step first:\n"
              "  python inference.py --input_dir demo/input --output_dir demo/output",
              file=sys.stderr)
        return 2

    stems = sorted(p.stem for p in IN_DIR.glob("*.npy"))
    rows, panels = [], []

    for stem in stems:
        lr = np.load(IN_DIR / f"{stem}.npy").astype(np.float32)
        out_path = OUT_DIR / f"{stem}.npy"
        if not out_path.is_file():
            print(f"  WARNING: missing output for {stem}, skipping")
            continue
        out = np.load(out_path).astype(np.float32)
        bic = bicubic_x2(lr)
        gt_path = GT_DIR / f"{stem}.npy"
        gt = np.load(gt_path).astype(np.float32) if gt_path.is_file() else None

        if gt is not None:
            rows.append((stem, psnr(bic, gt), psnr(out, gt)))
            panels.append((stem, lr, bic, out, gt))
        else:
            rows.append((stem, None, None))
            panels.append((stem, lr, bic, out, None))

    print()
    print("  Restoration quality on the demo set")
    print("  " + "-" * 62)
    print(f"  {'image':<16}{'bicubic x2':>12}{'RESTORED':>12}{'gain':>10}")
    print("  " + "-" * 62)
    gains = []
    for stem, pb, po in rows:
        if pb is None:
            print(f"  {stem:<16}{'--':>12}{'--':>12}{'':>10}   (no ground truth)")
        else:
            gains.append(po - pb)
            print(f"  {stem:<16}{pb:>11.2f}dB{po:>11.2f}dB{po - pb:>+9.2f}dB")
    print("  " + "-" * 62)
    if gains:
        print(f"  {'mean gain over bicubic':<40}{np.mean(gains):>+9.2f}dB")
    print("  Images prefixed 'test_' are official test inputs; no ground truth")
    print("  exists for them, so they are shown for visual inspection only.")
    print()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed - skipping comparison.png)")
        print("   pip install matplotlib   to enable the visual panel")
        return 0

    n = len(panels)
    fig, ax = plt.subplots(n, 4, figsize=(12.5, 3.2 * n), squeeze=False)
    for r, (stem, lr, bic, out, gt) in enumerate(panels):
        cells = [(lr, "degraded input 128x128"), (bic, "bicubic x2"),
                 (out, "RESTORED (ours)"), (gt, "ground truth 256x256")]
        for c, (img, title) in enumerate(cells):
            a = ax[r][c]
            a.axis("off")
            if img is None:
                a.text(0.5, 0.5, "no ground truth\n(official test image)",
                       ha="center", va="center", fontsize=9, color="0.45")
                continue
            a.imshow(img, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            label = title
            if gt is not None and c in (1, 2):
                label = f"{title}  {psnr(img, gt):.2f} dB"
            a.set_title(f"{stem} - {label}", fontsize=9)
    fig.suptitle("Degraded input -> restored output (final model O3_cont2_p72)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    dest = OUT_DIR / "comparison.png"
    fig.savefig(dest, dpi=110)
    print(f"  wrote {dest.relative_to(ROOT)}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
