# PACKAGE_MANIFEST

Every file in this repository and why it is here. **29 files, 7.14 MB.**

The package was assembled by copying only the files the inference pipeline
actually needs, then tested by running it from a directory outside the original
project to prove there are no hidden dependencies.

---

## Root

| File | Size | Why it is included |
|---|---|---|
| `inference.py` | 9.1 KB | **The entry point.** The only executable needed to restore images. Imports just `numpy` and `torch` plus `src.models.archs`. |
| `README.md` | 11.3 KB | Project explanation, validated metrics, architecture, install, commands, I/O formats, hardware, limitations. |
| `DEMO_GUIDE.md` | 5.8 KB | Step-by-step demo and video-recording procedure for teammates. |
| `PACKAGE_MANIFEST.md` | — | This file. |
| `requirements.txt` | 0.6 KB | Pinned dependency versions. Only `numpy` + `torch` are required; `matplotlib` is optional for the comparison figure. |
| `.gitignore` | 0.8 KB | Excludes `__pycache__`, virtualenvs, the KLA datasets, and bulk restorations — while explicitly **keeping** `weights/final_model.pt` and `demo/output/`. |
| `LICENSE` | 1.7 KB | MIT template. **Contains an ACTION REQUIRED block — the copyright holder is a `<<TEAM NAME>>` placeholder and the licence choice must be confirmed before publishing.** |

## `configs/`

| File | Size | Why it is included |
|---|---|---|
| `final.json` | 1.2 KB | The exact training configuration that produced the final checkpoint. **Documentation only — `inference.py` never reads it.** Its `resume` field names an intermediate training checkpoint (`checkpoints/O2_cont_p72_best.pt`) that is deliberately not shipped; that is a historical record of the training lineage, not a runtime path. |
| `environment.json` | 0.4 KB | The exact hardware and library versions that produced the checkpoint. Needed to interpret the reported runtime figures. |

## `src/`

| File | Size | Why it is included |
|---|---|---|
| `src/__init__.py` | 0 B | Package marker. Required for `from src.models.archs import build_model` to resolve. |
| `src/models/__init__.py` | 0 B | Package marker. Same reason. |
| `src/models/archs.py` | 21.6 KB | **The model source.** Contains `class EDSRUNet` (the final architecture, lines 448–495), the shared input/output policy `_Base` (204–239), `ResBlock` (83–95), `PixelShuffleUp` (191–198) and `build_model`. Imports only `math`, `typing` and `torch`. |

> `archs.py` also defines the eight other architecture families that were screened
> (`edsr_lite`, `rcan_lite`, `naf_sr`, `span_sr`, `rlfn_sr`, `simple_cnn`,
> `two_stage`, `edsr_freq`). They are kept because `build_model` dispatches over
> them in a single file and splitting it would mean editing verified source. They
> add ~15 KB and are never instantiated at inference.

Nothing else from the original `src/` tree is included. `src/data/`, `src/losses/`,
`src/training/`, `src/evaluation/` are training-time only and are **not imported**
by the inference path.

## `weights/`

| File | Size | Why it is included |
|---|---|---|
| `final_model.pt` | 3.64 MB | **The frozen final checkpoint** (`O3_cont2_p72`). Self-describing: carries `arch`, `arch_kwargs`, `params`, `metrics`, `frozen_at` and the 60-tensor state dict, so no config file is needed to load it. The repository is useless without this, and it is far below GitHub's 100 MB limit. |
| `final_model_config.json` | 1.0 KB | Human-readable copy of the checkpoint metadata (architecture, training hyper-parameters, source checkpoint). |

## `demo/input/` — 5 files, 320 KB

| File | Source | Why |
|---|---|---|
| `000489.npy` | held-out validation fold | Brain-coral texture. +2.89 dB over bicubic — visible fine-detail recovery. |
| `000560.npy` | held-out validation fold | Building facade. **+3.97 dB — the most visually convincing case**, noisy input becomes clean straight edges. |
| `002863.npy` | held-out validation fold | Grass/foliage. +3.07 dB — high-frequency organic texture. |
| `test_000002.npy` | official test set | Louvered structure. Real deliverable output; no ground truth exists. |
| `test_000004.npy` | official test set | Curved facade grid — the most striking official test image. |

All three validation images were verified to be in the **held-out validation
split and absent from the training split**, so the demo numbers are honest.

## `demo/ground_truth/` — 3 files, 768 KB

`000489.npy`, `000560.npy`, `002863.npy` — the 256×256 ground truths for the three
validation demo images. Included so the demo can compute and display a **real,
verifiable PSNR** rather than only showing pictures. The two `test_` images have
no ground truth anywhere (none was released), which is why only three are here.

## `demo/output/` — 6 files, 2.55 MB

| File | Why |
|---|---|
| `000489.npy`, `000560.npy`, `002863.npy`, `test_000002.npy`, `test_000004.npy` | The reference restorations, committed so a fresh run can be checked byte-for-byte. Verified **bit-identical** to the original frozen pipeline's output. |
| `comparison.png` | The 4-column visual panel (input · bicubic · restored · ground truth) generated by `compare.py`. Committed so the repository shows a result without anyone running anything — this is the frame for the video. |

## `demo/tools/`

| File | Size | Why |
|---|---|---|
| `compare.py` | 4.9 KB | Scores the restorations against ground truth and bicubic, prints the PSNR table, and renders `comparison.png`. Degrades gracefully without matplotlib. Written for this package; needs only numpy (+torch for the bicubic reference). |

---

## Deliberately excluded

| Excluded | Reason |
|---|---|
| The full 400-image test set and its restorations | ~127 MB. Not needed to demonstrate or verify the pipeline; regenerable in 31 s. Two representative test images are included instead. |
| `train/` (3,200 pairs, ~919 MB) | KLA-supplied data, not ours to redistribute. Git-ignored. |
| `src/data/`, `src/losses/`, `src/training/`, `src/evaluation/` | Training and evaluation only — verified by import audit to be unreachable from `inference.py`. |
| `train.py`, `scripts/`, `tests/` | Not required to run, demo, or reproduce the inference result. |
| All intermediate checkpoints (`checkpoints/*.pt`) | Superseded by `weights/final_model.pt`. Each is ~3.7 MB and none is needed. |
| `experiments/`, `logs/`, `results/`, `research/` | Research artefacts — evidence for the presentation, not for running the model. They live in the main project and in `FINAL_PPT_ASSETS/`. |
| `cache/`, `__pycache__/` | Regenerable. |
| Figures, reports, `.pptx`, `.pdf` | Presentation material. See `FINAL_PPT_ASSETS/`. |

---

## Verification performed on this exact folder

| Check | Result |
|---|---|
| Import audit (AST parse of all 4 Python files) | Third-party: `numpy`, `torch`, `matplotlib` (optional). Local: `src` only. |
| Every local module resolves inside the package | `src/models/archs.py` ✓, `src/__init__.py` ✓, `src/models/__init__.py` ✓ |
| Checkpoint path exists and loads | `weights/final_model.pt` ✓ — `edsr_unet`, 60 tensors, self-describing |
| Demo inputs exist | 5/5 ✓ |
| Scan for paths pointing back to the research directory | None in executable code. Two documentation-only `resume` / `source_checkpoint` strings in config JSON, noted above. |
| **Inference run from inside the package** | ✓ 5 images restored |
| **Inference run from a copy outside the project tree** | ✓ 5 images restored — proves self-containment |
| Determinism (isolated run vs in-place run) | ✓ byte-identical, max diff 0.00e+00 |
| Output matches the original frozen pipeline | ✓ byte-identical to `final_submission/restored/` for both test images |
| Demo PSNR matches official per-image metrics | ✓ exact to 0.00e+00 on all three validation images |
| `demo/tools/compare.py` runs and renders | ✓ table + `comparison.png` |
