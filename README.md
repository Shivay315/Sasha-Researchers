# AI-Based Restoration of Degraded Images for Semiconductor Inspection

**KLA / SEMICON India Hackathon 2026 — Problem Statement 01**

Team: `<<FILL IN>>` · Members: `<<FILL IN>>` · College: `<<FILL IN>>` · Contact: `<<FILL IN>>`

---

## Overview

Inspection images arrive degraded in two ways at once: they are captured at half
resolution and corrupted by strong signal-dependent speckle noise. This project
reverse-engineers that degradation from the supplied data, then trains a compact
convolutional network to invert it — jointly denoising and 2× super-resolving
each frame in a single feed-forward pass. The forward operator was recovered
non-parametrically by least squares from 1.79 M pixels and matches `cv2.INTER_CUBIC`
decimation to within the noise floor; the noise was measured to be multiplicative
(variance quadratic in signal, σ_speckle ≈ 0.16). Knowing both let us build a
validated degradation simulator and train on matched synthetic data, and it is
why the final model beats the best classical pipeline by **+2.38 dB** while running
at **12.9 images/second on a 4-core CPU** with under a million parameters.

## What the model does

**Input:** one `128×128` float32 degraded image (`NoisyLR`).
**Output:** one `256×256` float32 restored image — denoised and 2× upscaled.

The network predicts a *residual on top of bicubic upsampling*, so it never has
to relearn interpolation and stays stable on out-of-distribution content.

## Final model

| | |
|---|---|
| Name | **`O3_cont2_p72`** (shipped as `weights/final_model.pt`) |
| Architecture | `edsr_unet` — width 40, enc 2-2, mid 3, dec 2-2 |
| Parameters | **927,434** |
| Compute | **3.71 GMACs** at 128→256 |
| Training | 3 phases, ≈30 k iterations, ≈6.5 h CPU. Charbonnier loss, AdamW, warm-up + cosine, EMA 0.999, 35 % synthetic-degradation augmentation |

### Validated metrics — 336 held-out images, never used for training

| | PSNR | SSIM | LPIPS |
|---|---|---|---|
| bicubic ×2 | 22.9520 | 0.5300 | 0.4527 |
| best classical pipeline | 25.8975 | 0.6392 | 0.5266 |
| **final model** | **28.2804 dB** | **0.75233** | **0.31549** |

**+5.33 dB over bicubic · +2.38 dB over the best classical pipeline.**

Secondary: structural (high-frequency) subset **23.7852 dB** (n = 126) ·
worst-decile PSNR **22.7139 dB** · false-edge rate **0.00166** ·
gradient-energy ratio **0.51129** (< 1 — the model omits rather than invents).
LPIPS measured with the AlexNet backbone.

## Architecture summary

A two-level multi-scale encoder/decoder built from plain residual convolutions,
with a pixel-shuffle super-resolution head and an additive global bicubic skip:

```
input 1×128×128
  → pad to multiple of 4 → subtract 0.5 → Conv3×3 (1→40)
  → Encoder1: 2×ResBlock(40)          ──skip₁──┐
  → Down1: Conv3×3 s2 (40→60)                  │
  → Encoder2: 2×ResBlock(60)     ──skip₂──┐    │
  → Down2: Conv3×3 s2 (60→90)             │    │
  → Bottleneck: 3×ResBlock(90)            │    │
  → Up1: Conv1×1 + PixelShuffle(2) → 60   │    │
  → concat skip₂ → Conv1×1 (120→60) ──────┘    │
  → Decoder1: 2×ResBlock(60)                   │
  → Up2: Conv1×1 + PixelShuffle(2) → 40        │
  → concat skip₁ → Conv1×1 (80→40) ────────────┘
  → Decoder2: 2×ResBlock(40)
  → Head: Conv3×3 (40→4) + PixelShuffle(2)
  → ADD bicubic×2(input)  → crop padding
output 1×256×256
```

`ResBlock` = `x + Conv3×3(ReLU(Conv3×3(x)))`, no normalisation layers anywhere.
Channels grow 1.5× per downsample (40 → 60 → 90). The full source is
`src/models/archs.py`, `class EDSRUNet`.

---

## Installation

Requires Python 3.9+ (developed on 3.14.5).

```bash
pip install -r requirements.txt
```

Only **numpy** and **torch** are needed to run inference. `matplotlib` is listed
because the optional demo comparison figure uses it; the demo's PSNR table works
without it.

## Inference

```bash
python inference.py --input_dir <dir of .npy> --output_dir <dir for results>
```

`--input_dir` and `--output_dir` are the only required arguments. Useful options:

| Flag | Default | Meaning |
|---|---|---|
| `--weights` | `weights/final_model.pt` | checkpoint to load |
| `--batch_size` | `32` | images per forward pass |
| `--device` | `auto` | `auto` / `cuda` / `cpu` |
| `--precision` | `auto` | `auto` / `bf16` / `fp16` / `fp32` (bf16 on CUDA, fp32 on CPU) |
| `--io_workers` | `8` | disk read/write thread pool size |
| `--tta` | off | 8× self-ensembling: +0.058 dB but **10× slower** and worse LPIPS |
| `--compile` | off | `torch.compile`; only pays off for very large sets |
| `--renorm` | off | rescale each output to span exactly [0,1] — unvalidated, leave off |
| `--no_clip` | off | skip clipping to [0,1] — not recommended |

### Input format

- One `.npy` file per image, `float32`, single channel, shape `(H, W)` — the
  supplied data is `(128, 128)`.
- Values are **not** restricted to [0, 1]: the measured speckle pushes them
  outside (training range was `[-0.279, 2.158]`). Do **not** pre-clip the input.
- The script also accepts a parent directory and will recurse (it tolerates the
  released layout `Test_NoisyLR/NoisyLR/`), mirroring the tree in the output.

### Output format

- One `.npy` per input, **same filename**, `float32`, shape `(2H, 2W)` = `(256, 256)`.
- Clipped to `[0, 1]` by default, matching the ground-truth convention.
- Written to `--output_dir`, which is created if it does not exist.

## Running the demo

Five representative images ship with this repository.

```bash
python inference.py --input_dir demo/input --output_dir demo/output
python demo/tools/compare.py
```

The first command writes five restored `.npy` files into `demo/output/`.
The second prints a PSNR table and writes `demo/output/comparison.png`
(degraded input → bicubic → restored → ground truth).

Measured on the demo set: **+3.31 dB mean gain over bicubic.**

| image | source | bicubic ×2 | restored | gain |
|---|---|---|---|---|
| `000489` | held-out validation | 23.89 dB | **26.78 dB** | +2.89 dB |
| `000560` | held-out validation | 21.98 dB | **25.95 dB** | +3.97 dB |
| `002863` | held-out validation | 22.69 dB | **25.76 dB** | +3.07 dB |
| `test_000002` | official test set | — | — | no ground truth exists |
| `test_000004` | official test set | — | — | no ground truth exists |

The three scored images are from the **held-out validation fold** — they were
never used for training, and the PSNR values above reproduce the official
per-image metrics exactly. The two `test_` images are official test inputs
included to show real deliverable output; no ground truth exists for them.

> The demo set is included for **reproducibility and video demonstration only**.
> It is not a benchmark, and the 5-image numbers are not the headline result —
> the headline metrics are the 336-image validation figures above.

See **[DEMO_GUIDE.md](DEMO_GUIDE.md)** for the step-by-step video recording procedure.

## Where output is generated

| Command | Writes to |
|---|---|
| `python inference.py --input_dir demo/input --output_dir demo/output` | `demo/output/*.npy` (5 files) |
| `python demo/tools/compare.py` | `demo/output/comparison.png` |
| Full test set (data not shipped) | whatever you pass as `--output_dir` |

`demo/output/` is committed pre-populated, so you can verify a fresh run
reproduces it byte-for-byte.

## Hardware and device

The pipeline auto-detects CUDA and falls back to CPU. It was developed and
benchmarked entirely on CPU — **no GPU was available at any point in this project**,
including training.

| | |
|---|---|
| CPU | Intel Core i5-6400 @ 2.70 GHz, 4 cores / 4 threads |
| RAM | 7.87 GB |
| GPU | none (Intel HD Graphics 530, no CUDA) |
| OS | Windows 10 (10.0.19045) |
| Python / torch / numpy | 3.14.5 / 2.12.0+cpu / 2.4.6 |

**End-to-end runtime, 400 images, this CPU, batch 32: 31.0 s (12.9 img/s)** —
inference 27.6 s, disk I/O 0.26 s, model load 0.04 s, interpreter start-up ≈3.2 s.
On CUDA the script uses bfloat16 autocast automatically. Imports are restricted to
numpy and torch because start-up time counts toward the benchmarked total.

> Runtime was **not** measured on an H100. Any H100 figure would be an extrapolation.

## Limitations

1. **CPU-only training is the dominant constraint.** The model has ≈30 k iterations
   of what is conventionally a 300 k-iteration schedule, and the training curve had
   not flattened — a further cycle would very likely still improve it.
2. **Transformer / state-space (Mamba) / deep-unfolding families were rejected on
   measured compute cost, not on measured quality.** We make no claim to have
   out-performed them.
3. **The hardest cases are information-theoretically unrecoverable.** Per-image PSNR
   correlates with ground-truth gradient energy at r = −0.796; the worst images are
   pixel-scale texture below the input's Nyquist limit. The model smooths them
   rather than inventing detail — a deliberate choice for a fidelity-critical domain.
4. **The model is conservative by construction.** It reproduces 0.51× the edge energy
   of ground truth. This is not "zero hallucination", it is a measured false-edge
   rate of 0.00166.
5. **LPIPS was measured with the AlexNet backbone**; a VGG-based scorer will differ.
6. **Validation content is DIV2K-like while the official test set is Urban100-like.**
   The distribution shift is real and was planned for via synthetic augmentation,
   but validation numbers may be mildly optimistic for the test set.
7. The supplied dataset is **not literal semiconductor imagery** — it is natural and
   structural photography carrying the inspection-relevant degradation.

## Repository layout

```
.
├── README.md               this file
├── DEMO_GUIDE.md           step-by-step demo + video recording procedure
├── PACKAGE_MANIFEST.md     every file and why it is here
├── LICENSE                 MIT (confirm before publishing — see file)
├── requirements.txt
├── .gitignore
├── inference.py            the entry point; imports only numpy + torch
├── configs/
│   ├── final.json          training configuration (record; not read at inference)
│   └── environment.json    exact environment that produced the checkpoint
├── src/
│   └── models/archs.py     all architectures, incl. class EDSRUNet
├── weights/
│   ├── final_model.pt      the frozen final checkpoint (3.7 MB, self-describing)
│   └── final_model_config.json
└── demo/
    ├── input/              5 degraded inputs (.npy)
    ├── ground_truth/       3 ground truths for the validation images
    ├── output/             restored outputs + comparison.png
    └── tools/compare.py    scoring + visualisation helper
```

Note: `configs/final.json` is a **record of how the model was trained**, kept for
reproducibility. It is never read by `inference.py` — the checkpoint carries its
own `arch` and `arch_kwargs`. Its `resume` field names a training checkpoint from
an earlier phase that is deliberately not shipped.

## Data

The KLA-supplied `train/` and `Test_NoisyLR/` datasets are **not redistributed**
here (they are git-ignored). Only the 5-image demo subset is included. To restore
the full official test set, point the script at your local copy:

```bash
python inference.py --input_dir Test_NoisyLR/NoisyLR --output_dir restored
```
