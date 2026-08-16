# DEMO_GUIDE — running the model and recording the hackathon video

Everything below runs from the **repository root** (the folder containing
`inference.py`). Total time: about two minutes. No GPU needed, no dataset download.

The demo is **deterministic** — the same inputs produce byte-identical outputs on
every run, so you can re-record as many takes as you like and the numbers on
screen will never change.

---

## Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

Sanity check (should print the torch version and `False` on a CPU-only machine):

```bash
python -c "import torch, numpy; print(torch.__version__, torch.cuda.is_available())"
```

## Step 2 — Run the model

```bash
python inference.py --input_dir demo/input --output_dir demo/output
```

Expected terminal output (timings vary with your machine — everything else is fixed):

```
restored 5 images  (edsr_unet {'width': 40, 'enc': [2, 2], 'mid': 3, 'dec': [2, 2]})
  device=cpu precision=fp32 batch=32 tta=False compile=False
  model load  0.049s | read  0.003s | infer  0.432s | write  0.004s
  END-TO-END 0.490s  (10.2 img/s, 0.3 MPix in)
```

**This is the single most important frame of the video.** It shows the architecture,
the device, and the end-to-end timing in one screen.

## Step 3 — Show the input

Before or during step 2, show what the model is given:

```bash
python -c "import numpy as np; a=np.load('demo/input/000560.npy'); print(a.shape, a.dtype, f'range [{a.min():.3f}, {a.max():.3f}]')"
```

```
(128, 128) float32 range [-0.049, 1.571]
```

Talking point: *"128×128, single channel, and the values run outside [0, 1] —
that is the multiplicative speckle we measured. We deliberately do not clip it."*

## Step 4 — Show the inference running

Re-run step 2 on camera so the timing line appears live. If you want a longer,
more impressive run, point it at a bigger folder — but the 5-image demo is
enough and keeps the video tight.

## Step 5 — Show the restored output

```bash
python -c "import numpy as np; a=np.load('demo/output/000560.npy'); print(a.shape, a.dtype, f'range [{a.min():.3f}, {a.max():.3f}]')"
```

```
(256, 256) float32 range [0.003, 1.000]
```

Talking point: *"128×128 in, 256×256 out, clipped to [0,1] to match the
ground-truth convention. One forward pass — denoising and 2× super-resolution
happen together."*

## Step 6 — Show the comparison (recommended — this is the money shot)

```bash
python demo/tools/compare.py
```

```
  Restoration quality on the demo set
  --------------------------------------------------------------
  image             bicubic x2    RESTORED      gain
  --------------------------------------------------------------
  000489                23.89dB      26.78dB    +2.89dB
  000560                21.98dB      25.95dB    +3.97dB
  002863                22.69dB      25.76dB    +3.07dB
  test_000002               --          --             (no ground truth)
  test_000004               --          --             (no ground truth)
  --------------------------------------------------------------
  mean gain over bicubic                      +3.31dB
```

Then open the generated image:

```
demo/output/comparison.png
```

It is a 4-column panel — **degraded input · bicubic ×2 · restored (ours) · ground
truth** — for all five demo images. Hold on the `000560` row (the building facade):
the noisy input is barely readable and the restored version recovers clean,
straight architectural edges. `test_000004` (the curved facade grid) is the most
striking of the official test images.

## Step 7 — Capture for the video

Suggested 60–90 second cut:

| Time | Show | Say |
|---|---|---|
| 0:00–0:10 | `demo/input/` file listing, then step 3 output | "The input is a 128×128 noisy half-resolution capture." |
| 0:10–0:25 | Step 2 running live | "One command, numpy and torch only, no GPU." |
| 0:25–0:35 | The `END-TO-END` line | "5 images in half a second on a 4-core CPU — 31 seconds for the full 400-image test set." |
| 0:35–0:50 | Step 6 terminal table | "+3.31 dB over bicubic on these; 28.28 dB across the full 336-image held-out set." |
| 0:50–1:20 | `comparison.png`, hold on `000560` and `test_000004` | "Denoising and 2× super-resolution in a single pass, from a 927 k-parameter model." |

**Recording tips**

- Increase your terminal font size before recording; the timing line is the payoff.
- Delete `demo/output/*.npy` before the take so viewers see the files being created:
  ```bash
  python -c "import pathlib; [p.unlink() for p in pathlib.Path('demo/output').glob('*.npy')]"
  ```
- If you want a slower, more visible run, add `--batch_size 1`.

**Claims that are safe to make on camera**

- 28.2804 dB PSNR / 0.75233 SSIM / 0.31549 LPIPS on 336 held-out images
- +5.33 dB over bicubic, +2.38 dB over the best classical pipeline
- 927,434 parameters, 3.71 GMACs, 31.0 s for 400 images on a 4-core CPU

**Claims to avoid** — say none of these:

- any H100 or GPU timing (never measured — this project had no GPU)
- "beats transformers/Mamba" (those were excluded on cost, never benchmarked on quality)
- "zero hallucination" (say: measured false-edge rate 0.00166)
- "novel architecture" (it is a standard multi-scale conv encoder/decoder)
- calling the dataset literal semiconductor wafer imagery (it is not)

## If something goes wrong

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'torch'` | `pip install -r requirements.txt` |
| `ERROR: input_dir 'demo/input' is not a directory` | You are not in the repository root. `cd` to the folder holding `inference.py`. |
| `ERROR: no restored .npy files in demo/output` | Run step 2 before step 6. |
| `(matplotlib not installed - skipping comparison.png)` | `pip install matplotlib` — the PSNR table still works without it. |
| Numbers differ from this guide | They should not. Confirm `weights/final_model.pt` is unmodified and you are on the demo inputs. |
